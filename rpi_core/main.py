"""
Lucid CSI System — Master Orchestrator
Module: rpi_core/main.py

Ties together all 6 edge pipelines on Raspberry Pi 5:
1. CSISerialReader: Ingests 100Hz 52-subcarrier raw amplitudes into 30s ring buffer.
2. MotionGatekeeper: 3-state machine filtering macroscopic bed movements.
3. DSPPipeline: 4th-order Butterworth bandpass and PCA/ICA signal extraction.
4. FeatureExtractor: Computes 7 clinical and physiological REM markers.
5. REMClassifier: Evaluates P(REM) >= 80% with sleep onset and atonia safety gates.
6. AudioController: Closed-loop fade-in audio cue with instantaneous motion abort.
"""

import os
import sys
import time
import argparse
import yaml
import csv
import json
from datetime import datetime

from serial_reader import CSISerialReader
from state_machine import MotionGatekeeper, SystemState
from dsp_pipeline import DSPPipeline
from feature_extractor import FeatureExtractor
from rem_classifier import REMClassifier
from audio_controller import AudioController

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False


def load_config(config_path="config.yaml"):
    if not os.path.isabs(config_path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Lucid CSI Edge Orchestrator for Raspberry Pi 5")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--simulate", action="store_true", help="Run with synthetic 100Hz CSI wave data (no hardware needed)")
    parser.add_argument("--port", default=None, help="Override serial port (e.g. /dev/ttyACM0)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("=" * 70)
    print("🌙 Lucid CSI System — Contactless REM Sleep & Lucid Cue Induction")
    print("=" * 70)

    # 1. Initialize Subsystems
    port = args.port or cfg['rf_csi']['serial_port']
    baud = cfg['rf_csi']['baud_rate']
    simulate = args.simulate

    reader = CSISerialReader(
        port=port,
        baud_rate=baud,
        buffer_len=cfg['windowing']['ring_buffer_size'],
        subcarriers=cfg['rf_csi']['subcarriers_count'],
        simulate=simulate
    )

    gatekeeper = MotionGatekeeper(
        var_multiplier=cfg['gatekeeper']['motion_var_multiplier'],
        settling_time_sec=cfg['gatekeeper']['settling_time_sec'],
        motion_window_sec=cfg['gatekeeper']['motion_window_sec'],
        sample_rate_hz=cfg['windowing']['sample_rate_hz']
    )

    dsp = DSPPipeline(
        sample_rate_hz=cfg['windowing']['sample_rate_hz'],
        resp_band=tuple(cfg['dsp_bands']['resp_band_hz']),
        cardiac_band=tuple(cfg['dsp_bands']['cardiac_band_hz']),
        order=cfg['dsp_bands']['butterworth_order']
    )

    extractor = FeatureExtractor(sample_rate_hz=cfg['windowing']['sample_rate_hz'])

    classifier = REMClassifier(
        mode=cfg['ai_logic']['model_mode'],
        model_path=cfg['ai_logic'].get('ml_model_path'),
        cooldown_minutes=cfg['ai_logic']['cooldown_after_cue_min'],
        prob_threshold=cfg['ai_logic']['rem_prob_threshold']
    )

    audio = AudioController(
        cue_path=cfg['audio']['cue_file_path'],
        fade_duration_sec=cfg['audio']['fade_in_duration_sec'],
        max_volume=cfg['audio']['max_target_volume'],
        initial_volume=cfg['audio']['initial_volume']
    )

    # Setup MQTT for InfluxDB / Grafana Telemetry
    mqtt_client = None
    if MQTT_AVAILABLE:
        try:
            mqtt_client = mqtt.Client()
            mqtt_client.connect(cfg['logging']['mqtt_broker_host'], cfg['logging']['mqtt_broker_port'], 60)
            mqtt_client.loop_start()
            print(f"[✓] Connected to Telemetry Broker ({cfg['logging']['mqtt_broker_host']}:{cfg['logging']['mqtt_broker_port']})")
        except Exception as e:
            print(f"[!] MQTT disabled (Could not connect to broker: {e})")

    # CSV Logging Setup
    log_dir = cfg['logging']['data_log_dir']
    os.makedirs(log_dir, exist_ok=True)
    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(log_dir, f"session_{session_ts}.csv")
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "timestamp", "sleep_elapsed_min", "state", "atonia_sec", "v2s",
        "resp_rate_bpm", "resp_irregularity_std", "resp_spectral_entropy",
        "hr_bpm_est", "hr_bpm_delta", "cardiac_envelope_var", "ultradian_prior",
        "p_rem", "trigger_authorized"
    ])
    csv_file.flush()

    print(f"[✓] Data logging active at: {csv_path}")
    print(f"[✓] Starting CSI Ingestion (Port: {port}, Simulate: {simulate})...")
    reader.start()

    session_start_time = time.time()
    slide_step = cfg['windowing']['slide_step_sec']  # 5 seconds
    next_eval_time = session_start_time + slide_step

    try:
        while True:
            now = time.time()
            if now < next_eval_time:
                time.sleep(0.1)
                continue

            next_eval_time = now + slide_step
            sleep_elapsed_min = (now - session_start_time) / 60.0

            # 1. Fetch latest 30-second CSI amplitude matrix (3000 x 52)
            csi_window = reader.get_latest_window(samples=cfg['windowing']['ring_buffer_size'])

            # 2. Gatekeeper: Evaluate macroscopic motion
            state, atonia_sec, v2s, b_var = gatekeeper.update(csi_window)

            # Skip DSP if actively in violent motion
            if state == SystemState.MOTION_ARTIFACT:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] 🚨 MOTION DETECTED (v2s: {v2s:.2f} > 3.5x b_var). Pausing DSP.")
                csv_writer.writerow([
                    datetime.now().isoformat(), round(sleep_elapsed_min, 2), state.value,
                    0.0, round(v2s, 3), 0, 0, 0, 0, 0, 0, 0, 0.0, False
                ])
                csv_file.flush()
                continue

            # 3. DSP Pipeline: Butterworth Bandpass + PCA/ICA
            s_resp, s_cardiac = dsp.process_window(csi_window)

            # 4. Feature Extraction: 7 Dimensions
            features = extractor.extract_features(s_resp, s_cardiac, atonia_sec, sleep_elapsed_min)

            # 5. AI REM Classifier
            p_rem, authorized, gate_reason = classifier.predict_rem_probability(
                features, sleep_elapsed_min, atonia_sec
            )

            # 6. Audio Cue Closed-Loop Triggering
            if authorized:
                print(f"\n✨ [TRIGGER AUTHORIZED] P(REM) = {p_rem:.1%} | {gate_reason}")
                classifier.record_cue_fired()

                def on_cue_abort(vol, elapsed):
                    print(f"[!] Closed-loop abort recorded at volume {vol:.1%} after {elapsed:.1f}s")

                def on_cue_complete(final_vol):
                    print(f"[✓] Cue completed smoothly at volume {final_vol:.1%}")

                audio.trigger_cue(
                    get_state_callback=lambda: gatekeeper.state,
                    on_complete_callback=on_cue_complete,
                    on_abort_callback=on_cue_abort
                )

            # Status output
            print(f"[{datetime.now().strftime('%H:%M:%S')}] State: {state.value:<18} | "
                  f"Resp: {features['resp_rate_bpm']:4.1f} bpm | HR: {features['hr_bpm_est']:4.1f} bpm | "
                  f"Atonia: {atonia_sec:4.0f}s | P(REM): {p_rem:5.1%}")

            # 7. Telemetry & Log Persistence
            csv_writer.writerow([
                datetime.now().isoformat(), round(sleep_elapsed_min, 2), state.value,
                round(atonia_sec, 1), round(v2s, 3),
                round(features['resp_rate_bpm'], 1), round(features['resp_irregularity_std'], 4),
                round(features['resp_spectral_entropy'], 4), round(features['hr_bpm_est'], 1),
                round(features['hr_bpm_delta'], 2), round(features['cardiac_envelope_var'], 4),
                round(features['ultradian_prior'], 4), round(p_rem, 4), authorized
            ])
            csv_file.flush()

            if mqtt_client:
                telemetry_payload = {
                    "timestamp": time.time(),
                    "state": state.value,
                    "atonia_sec": atonia_sec,
                    "resp_rate_bpm": features['resp_rate_bpm'],
                    "hr_bpm_est": features['hr_bpm_est'],
                    "p_rem": p_rem,
                    "trigger_authorized": authorized
                }
                mqtt_client.publish(cfg['logging']['mqtt_topic_telemetry'], json.dumps(telemetry_payload))

    except KeyboardInterrupt:
        print("\n[+] Graceful shutdown requested...")
    finally:
        reader.stop()
        csv_file.close()
        if mqtt_client:
            mqtt_client.loop_stop()
            mqtt_client.disconnect()
        print("[✓] Session terminated cleanly.")


if __name__ == "__main__":
    main()
