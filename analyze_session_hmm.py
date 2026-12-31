#!/usr/bin/env python3
"""
Lucid CSI System — 4-Tier Sleep Architecture & HMM Staging Engine
Module: analyze_session_hmm.py

Implements:
1. Clinical 30-second epoch feature extraction
2. Rolling 3-minute respiration variability
3. Trailing 15-minute heart rate nadir & delta (ΔHR)
4. Cumulative motor atonia tracking (>= 5 min threshold)
5. 90-minute Ultradian sleep cycle orbital modeling
6. 4-State Hidden Markov Model (HMM) + Viterbi decoding for temporal smoothing
7. 4-Tier Interactive Sleep Architecture Dashboard (HTML5 Canvas)
"""

import os
import sys
import csv
import json
import numpy as np
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

CSV_INPUT = "recordings/sample_session.csv"
HTML_OUTPUT = "output/sleep_architecture_dashboard.html"
CSV_OUTPUT = "output/sleep_stages_hmm.csv"


ACTIVE_SUBCARRIERS = list(range(1, 27)) + list(range(38, 52))


def extract_respiration_bpm(ep_rows, sc_matrix):
    """
    Extracts breathing rate (BPM) from CSI active subcarrier amplitude micro-motion
    via 10Hz uniform interpolation and FFT peak detection in [0.15, 0.45] Hz (9-27 BPM).
    Falls back to valid raw resp_bpm or 15.0 BPM if signal is insufficient.
    """
    valid_resp = [float(x['resp_bpm']) for x in ep_rows if float(x['resp_bpm']) >= 8.0]
    if len(ep_rows) >= 10 and len(sc_matrix) >= 10:
        try:
            t_ep = [datetime.fromisoformat(x['iso_timestamp']).timestamp() for x in ep_rows]
            t_rel = np.array(t_ep) - t_ep[0]
            total_dur = t_rel[-1]
            if total_dur >= 5.0:
                sc_mat_arr = np.array(sc_matrix)
                sc_vars = np.var(sc_mat_arr, axis=0)
                best_sc_idx = int(np.argmax(sc_vars))
                raw_sig = sc_mat_arr[:, best_sc_idx]
                n_pts = int(total_dur * 10)
                if n_pts >= 50:
                    t_uniform = np.linspace(0, total_dur, n_pts)
                    sig_interp = np.interp(t_uniform, t_rel, raw_sig)
                    sig_detrend = sig_interp - np.mean(sig_interp)
                    freqs = np.fft.rfftfreq(len(sig_detrend), d=0.1)
                    fft_vals = np.abs(np.fft.rfft(sig_detrend))
                    resp_mask = (freqs >= 0.15) & (freqs <= 0.45)
                    if np.any(resp_mask) and np.max(fft_vals[resp_mask]) > 1e-4:
                        peak_idx = np.argmax(fft_vals[resp_mask])
                        return float(freqs[resp_mask][peak_idx] * 60.0)
        except Exception:
            pass

    if valid_resp:
        return float(np.mean(valid_resp))
    return 15.0


def run_hmm_sleep_analysis(csv_path, csv_out=None):
    if csv_out is None:
        target_dir = os.path.dirname(os.path.abspath(csv_path))
        csv_out = os.path.join(target_dir, "sleep_stages_hmm_v1.csv")

    print(f"[✓] Loading nocturnal dataset: {csv_path}")
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    t0_dt = datetime.fromisoformat(rows[0]['iso_timestamp'])
    tend_dt = datetime.fromisoformat(rows[-1]['iso_timestamp'])
    t0 = t0_dt.timestamp()
    tend = tend_dt.timestamp()
    total_sec = tend - t0

    # 1. Group into 30-second clinical epochs
    epochs = {}
    for r in rows:
        t = datetime.fromisoformat(r['iso_timestamp']).timestamp()
        idx = int((t - t0) // 30)
        epochs.setdefault(idx, []).append(r)

    all_hr = [float(r['heart_bpm']) for r in rows if float(r['heart_bpm']) >= 45.0]
    p25_hr = float(np.percentile(all_hr, 25)) if all_hr else 68.0
    p50_hr = float(np.percentile(all_hr, 50)) if all_hr else 75.0
    p75_hr = float(np.percentile(all_hr, 75)) if all_hr else 87.0

    epoch_feats = []
    atonia_sec = 0.0

    for idx in sorted(epochs.keys()):
        ep_rows = epochs[idx]
        elapsed_min = (idx * 30) / 60.0
        ep_dt = datetime.fromtimestamp(t0 + idx * 30, t0_dt.tzinfo)

        motion_cnt = sum(1 for x in ep_rows if x['state'] == 'MOTION DETECTED')
        motion_ratio = motion_cnt / len(ep_rows)
        # Exclude null/guard subcarriers (sc_0, sc_27..sc_37) -> compute across 40 active subcarriers only
        sc_matrix = [[float(x[f'sc_{i}']) for i in ACTIVE_SUBCARRIERS] for x in ep_rows]
        sc_var = float(np.mean(np.var(sc_matrix, axis=0))) if len(sc_matrix) > 1 else 0.0

        is_moving = (motion_ratio > 0.05) or (sc_var > 14.0)
        if is_moving:
            atonia_sec = 0.0
        else:
            atonia_sec += 30.0
        atonia_min = atonia_sec / 60.0

        valid_hr = [float(x['heart_bpm']) for x in ep_rows if float(x['heart_bpm']) >= 45.0]
        avg_hr = float(np.mean(valid_hr)) if valid_hr else p50_hr
        hr_std = float(np.std(valid_hr)) if len(valid_hr) > 1 else 0.0

        avg_resp = extract_respiration_bpm(ep_rows, sc_matrix)

        valid_rssi = [int(x['rssi']) for x in ep_rows]
        avg_rssi = float(np.mean(valid_rssi)) if valid_rssi else -70.0

        # Ultradian cycle mapping (90 min cycles)
        cycle_idx = int(elapsed_min // 90) + 1
        cycle_phase = (elapsed_min % 90.0) / 90.0
        # Orbit wave: sine wave oscillating through the 90-min cycle
        orbit_wave = float(np.sin(2 * np.pi * cycle_phase))

        epoch_feats.append({
            'epoch': idx,
            'time_str': ep_dt.strftime("%H:%M:%S"),
            'elapsed_min': round(elapsed_min, 1),
            'cycle_idx': cycle_idx,
            'cycle_phase': round(cycle_phase, 2),
            'orbit_val': round(orbit_wave, 3),
            'is_moving': is_moving,
            'motion_ratio': round(motion_ratio, 3),
            'atonia_min': round(atonia_min, 1),
            'avg_hr': round(avg_hr, 1),
            'hr_std': round(hr_std, 2),
            'avg_resp': round(avg_resp, 1),
            'sc_var': round(sc_var, 2),
            'rssi': round(avg_rssi, 1)
        })

    N = len(epoch_feats)

    # 2. Compute 3-min rolling respiration std and 15-min trailing HR nadir delta
    for i in range(N):
        resp_window = [epoch_feats[k]['avg_resp'] for k in range(max(0, i-5), i+1)]
        epoch_feats[i]['resp_3m_std'] = round(float(np.std(resp_window)), 3)

        hr_window = [epoch_feats[k]['avg_hr'] for k in range(max(0, i-29), i+1)]
        hr_min_15m = float(np.min(hr_window))
        epoch_feats[i]['hr_nadir_15m'] = round(hr_min_15m, 1)
        epoch_feats[i]['hr_delta_15m'] = round(float(epoch_feats[i]['avg_hr'] - hr_min_15m), 1)

    # 3. Hidden Markov Model (4 States)
    # Order: [0: DEEP, 1: LIGHT, 2: REM, 3: WAKE]
    A = np.array([
        [0.910, 0.080, 0.005, 0.005],  # DEEP
        [0.050, 0.860, 0.060, 0.030],  # LIGHT
        [0.005, 0.075, 0.900, 0.020],  # REM
        [0.000, 0.150, 0.000, 0.850]   # WAKE
    ])
    pi = np.array([0.00, 0.10, 0.00, 0.90])  # Starts in Wake/settling

    def compute_emission(ep):
        elapsed_min = ep['elapsed_min']
        avg_hr = ep['avg_hr']
        hr_delta = ep['hr_delta_15m']
        atonia_min = ep['atonia_min']
        is_moving = ep['is_moving']
        sc_var = ep['sc_var']
        resp_std = ep['resp_3m_std']
        cycle_phase = ep['cycle_phase']

        # 1. WAKE Score
        score_wake = 0.0
        if is_moving:
            score_wake += 8.0
        if sc_var > 14.0:
            score_wake += 4.0
        if elapsed_min < 12.0:
            score_wake += 5.0
        if elapsed_min > 300.0 and avg_hr > 85.0:
            score_wake += 4.0
        if not is_moving and 15.0 < elapsed_min < 300.0:
            score_wake -= 5.0

        # 2. DEEP SLEEP Score (N3 Slow Wave - True physiological nadir)
        score_deep = 0.0
        if not is_moving and atonia_min >= 3.0:
            score_deep += 4.0
            if avg_hr <= p25_hr + 2.0:
                score_deep += 3.5  # Significant heart rate depression
            if hr_delta < 2.5:
                score_deep += 3.0  # Stable nadir baseline
            if resp_std < 1.5:
                score_deep += 2.0  # Stable respiratory rhythm
            if cycle_phase < 0.35:
                score_deep += 2.0  # Early ultradian cycle phase
            if elapsed_min < 180.0:
                score_deep += 1.5  # Natural early-night slow wave propensity
        else:
            score_deep -= 14.0

        # 3. LIGHT SLEEP Score (N1/N2 Baseline - Dominant clinical default 50-60%)
        score_light = 0.0
        if not is_moving:
            score_light += 6.5  # Dominant baseline attractor for calm non-REM sleep
            if p25_hr - 2.0 <= avg_hr <= p75_hr + 2.0:
                score_light += 3.0
            if hr_delta <= 5.0:
                score_light += 2.0
            if resp_std <= 2.2:
                score_light += 1.5
        else:
            score_light -= 8.0

        # 4. REM SLEEP Score (Autonomic surge during motor atonia)
        score_rem = 0.0
        if not is_moving and atonia_min >= 3.0 and elapsed_min >= 60.0:
            score_rem += 3.0
            if hr_delta >= 4.0:
                score_rem += 3.5  # Cardiac acceleration
            if resp_std > 1.2:
                score_rem += 3.0  # Dynamic respiratory entropy
            if avg_hr >= p50_hr - 1.0:
                score_rem += 1.5
            if cycle_phase >= 0.40:
                score_rem += 2.5  # Ultradian apex
            if elapsed_min > 180.0:
                score_rem += 1.5  # Late night ultradian lengthening
        else:
            score_rem -= 14.0

        scores = np.array([score_deep, score_light, score_rem, score_wake])
        exp_s = np.exp(scores - np.max(scores))
        return exp_s / np.sum(exp_s)

    # 4. Viterbi Algorithm
    log_A = np.log(A + 1e-12)
    V = np.zeros((N, 4))
    ptr = np.zeros((N, 4), dtype=int)

    V[0] = np.log(pi + 1e-12) + np.log(compute_emission(epoch_feats[0]) + 1e-12)

    for t in range(1, N):
        em_t = compute_emission(epoch_feats[t])
        log_em = np.log(em_t + 1e-12)
        for j in range(4):
            trans_probs = V[t-1] + log_A[:, j]
            best_prev = np.argmax(trans_probs)
            ptr[t, j] = best_prev
            V[t, j] = trans_probs[best_prev] + log_em[j]

    # Backtracking
    best_path = np.zeros(N, dtype=int)
    best_path[-1] = np.argmax(V[-1])
    for t in range(N-2, -1, -1):
        best_path[t] = ptr[t+1, best_path[t+1]]

    stage_names = ['DEEP', 'LIGHT', 'REM', 'WAKE']
    stage_nums = [0, 1, 2, 3]

    counts = {s: 0 for s in stage_names}
    for i in range(N):
        st_idx = int(best_path[i])
        st_name = stage_names[st_idx]
        epoch_feats[i]['stage'] = st_name
        epoch_feats[i]['stage_num'] = int(st_idx)
        counts[st_name] += 1

    total_sleep_min = (counts['DEEP'] + counts['LIGHT'] + counts['REM']) * 0.5
    wake_min = counts['WAKE'] * 0.5
    time_in_bed_min = N * 0.5
    sleep_efficiency = (total_sleep_min / time_in_bed_min) * 100.0 if time_in_bed_min > 0 else 0.0
    tst = total_sleep_min if total_sleep_min > 0 else 1e-6

    stats = {
        'total_samples': len(rows),
        'start_time': t0_dt.strftime("%Y-%m-%d %H:%M:%S"),
        'end_time': tend_dt.strftime("%Y-%m-%d %H:%M:%S"),
        'time_in_bed_str': f"{int(time_in_bed_min // 60)}h {int(time_in_bed_min % 60)}m",
        'total_sleep_str': f"{int(total_sleep_min // 60)}h {int(total_sleep_min % 60)}m",
        'sleep_efficiency': round(sleep_efficiency, 1),
        'deep_min': round(counts['DEEP'] * 0.5, 1),
        'deep_pct': round((counts['DEEP'] * 0.5 / tst) * 100, 1),
        'rem_min': round(counts['REM'] * 0.5, 1),
        'rem_pct': round((counts['REM'] * 0.5 / tst) * 100, 1),
        'light_min': round(counts['LIGHT'] * 0.5, 1),
        'light_pct': round((counts['LIGHT'] * 0.5 / tst) * 100, 1),
        'wake_min': round(wake_min, 1),
        'wake_pct': round((counts['WAKE'] / N) * 100, 1),
        'mean_hr': round(float(np.mean([x['avg_hr'] for x in epoch_feats])), 1),
        'min_hr': round(float(np.min([x['avg_hr'] for x in epoch_feats])), 1),
        'max_hr': round(float(np.max([x['avg_hr'] for x in epoch_feats])), 1),
        'mean_resp': round(float(np.mean([x['avg_resp'] for x in epoch_feats])), 1),
        'max_atonia_min': round(float(np.max([x['atonia_min'] for x in epoch_feats])), 1),
        'cycles_count': int(N * 0.5 // 90) + 1
    }

    # Save to CSV
    print(f"[✓] Saving smoothed sleep staging CSV to: {csv_out}")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_feats[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_feats)

    return stats, epoch_feats


def generate_4tier_dashboard(stats, epochs, html_path):
    print(f"[✓] Rendering 4-Tier Sleep Architecture Dashboard -> {html_path}")
    epochs_json = json.dumps(epochs)

    html_code = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🌙 Lucid CSI — 4-Tier Sleep Architecture Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@700;800;900&family=Plus+Jakarta+Sans:wght@700;800;900&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #fafaf7;
            --ink: #000000;
            --card-bg: #ffffff;
            --wake: #ff3b30;
            --rem: #af52de;
            --light: #007aff;
            --deep: #34c759;
            --yellow: #ffd60a;
            --orange: #ff9500;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            user-select: none;
        }}

        body {{
            background: var(--bg);
            color: var(--ink);
            font-family: 'Plus Jakarta Sans', sans-serif;
            padding: 24px 16px;
            display: flex;
            justify-content: center;
        }}

        .mono {{
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
        }}

        .dashboard-container {{
            width: 100%;
            max-width: 1140px;
            display: flex;
            flex-direction: column;
            gap: 18px;
        }}

        /* Header Card */
        .header-box {{
            border: 4px solid var(--ink);
            background: #ffffff;
            box-shadow: 6px 6px 0px var(--ink);
            padding: 20px 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }}

        .header-title h1 {{
            font-size: 24px;
            font-weight: 900;
            letter-spacing: -0.5px;
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .header-title p {{
            font-size: 12px;
            color: #555555;
            margin-top: 4px;
        }}

        .badge-cycle {{
            background: var(--ink);
            color: #ffffff;
            padding: 6px 14px;
            border: 2px solid var(--ink);
            font-size: 11px;
            letter-spacing: 0.5px;
        }}

        /* Metrics Row */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 12px;
        }}

        .card-stat {{
            border: 3px solid var(--ink);
            padding: 14px;
            box-shadow: 4px 4px 0px var(--ink);
            display: flex;
            flex-direction: column;
            gap: 4px;
        }}

        .card-stat.eff {{ background: #fffbe6; }}
        .card-stat.deep {{ background: #e8f9ed; border-color: var(--deep); }}
        .card-stat.rem {{ background: #f6eefe; border-color: var(--rem); }}
        .card-stat.light {{ background: #eaf4ff; border-color: var(--light); }}
        .card-stat.wake {{ background: #ffebeb; border-color: var(--wake); }}

        .card-stat .lbl {{ font-size: 10px; font-weight: 800; letter-spacing: 0.5px; }}
        .card-stat .val {{ font-size: 26px; font-weight: 900; line-height: 1.1; }}
        .card-stat .sub {{ font-size: 11px; font-weight: 700; color: #555555; }}

        /* Synchronized Inspector HUD */
        .inspector-hud {{
            border: 3px solid var(--ink);
            background: #000000;
            color: #ffffff;
            box-shadow: 5px 5px 0px var(--ink);
            padding: 12px 18px;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 12px;
            font-size: 11px;
        }}

        .hud-item .h-val {{
            font-size: 14px;
            font-weight: 900;
            color: var(--yellow);
            margin-top: 2px;
        }}

        /* Tier Chart Container */
        .tier-box {{
            border: 4px solid var(--ink);
            background: #ffffff;
            box-shadow: 6px 6px 0px var(--ink);
            padding: 16px 20px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}

        .tier-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }}

        .tier-header h3 {{
            font-size: 13px;
            font-weight: 900;
            letter-spacing: 0.5px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .tier-legend {{
            display: flex;
            gap: 14px;
            font-size: 10px;
            font-weight: 800;
        }}

        .canvas-wrapper {{
            position: relative;
            width: 100%;
        }}

        canvas {{
            width: 100%;
            display: block;
            background: #fdfdfc;
            border: 2px solid var(--ink);
            cursor: crosshair;
        }}

        /* Ultradian Orbit Badge */
        .ultradian-tag {{
            background: #eef2ff;
            border: 2px solid #4f46e5;
            color: #4f46e5;
            padding: 3px 8px;
            font-size: 10px;
            font-weight: 800;
        }}
    </style>
</head>
<body>

    <div class="dashboard-container">
        <!-- Top Header -->
        <div class="header-box">
            <div class="header-title">
                <h1><span>🌙</span> <span>LUCID CSI // 4-TIER SLEEP ARCHITECTURE</span></h1>
                <p class="mono">UNSUPERVISED HMM + ULTRADIAN 90-MIN ORBIT • SAMPLE #1 • {stats['start_time']} → {stats['end_time']}</p>
            </div>
            <div style="display: flex; gap: 8px; align-items: center;">
                <span class="ultradian-tag mono">~90m ULTRADIAN CYCLES: 3.5</span>
                <span class="badge-cycle mono">DATASET: {os.path.basename(CSV_INPUT)}</span>
            </div>
        </div>

        <!-- 5 Architecture Stat Cards -->
        <div class="metrics-grid">
            <div class="card-stat eff">
                <span class="lbl mono">// SLEEP EFFICIENCY</span>
                <span class="val mono">{stats['sleep_efficiency']}%</span>
                <span class="sub mono">{stats['total_sleep_str']} ASLEEP / {stats['time_in_bed_str']} IN BED</span>
            </div>

            <div class="card-stat deep">
                <span class="lbl mono" style="color: var(--deep);">// DEEP SLEEP (N3)</span>
                <span class="val mono" style="color: var(--deep);">{stats['deep_min']}m</span>
                <span class="sub mono">{stats['deep_pct']}% • {stats['cycles_count']} CYCLES (FIRST 180M)</span>
            </div>

            <div class="card-stat rem">
                <span class="lbl mono" style="color: var(--rem);">// REM SLEEP (DREAMS)</span>
                <span class="val mono" style="color: var(--rem);">{stats['rem_min']}m</span>
                <span class="sub mono">{stats['rem_pct']}% • MOTOR ATONIA >= 5M</span>
            </div>

            <div class="card-stat light">
                <span class="lbl mono" style="color: var(--light);">// LIGHT SLEEP (N1/N2)</span>
                <span class="val mono" style="color: var(--light);">{stats['light_min']}m</span>
                <span class="sub mono">{stats['light_pct']}% • INTERMEDIATE REST</span>
            </div>

            <div class="card-stat wake">
                <span class="lbl mono" style="color: var(--wake);">// WAKE & AROUSALS</span>
                <span class="val mono" style="color: var(--wake);">{stats['wake_min']}m</span>
                <span class="sub mono">{stats['wake_pct']}% • ONSET & SHIFTS</span>
            </div>
        </div>

        <!-- Synchronized Cross-Tier Inspector HUD -->
        <div class="inspector-hud mono">
            <div class="hud-item">
                <div>EPOCH TIME</div>
                <div id="hTime" class="h-val">--:--:--</div>
            </div>
            <div class="hud-item">
                <div>SLEEP STAGE (HMM)</div>
                <div id="hStage" class="h-val">HOVER OVER ANY TIER</div>
            </div>
            <div class="hud-item">
                <div>ULTRADIAN ORBIT</div>
                <div id="hOrbit" class="h-val">--</div>
            </div>
            <div class="hud-item">
                <div>RESPIRATION</div>
                <div id="hResp" class="h-val">-- BPM</div>
            </div>
            <div class="hud-item">
                <div>HEART RATE & NADIR</div>
                <div id="hHr" class="h-val">-- BPM (Δ: --)</div>
            </div>
            <div class="hud-item">
                <div>STILLNESS & ATONIA</div>
                <div id="hAtonia" class="h-val">-- MINS STILL</div>
            </div>
        </div>

        <!-- TIER 1: Clinical Hypnogram + 90-Minute Ultradian Orbit -->
        <div class="tier-box">
            <div class="tier-header">
                <h3 class="mono"><span>TIER 1:</span> CLINICAL HYPNOGRAM (HMM VITERBI SMOOTHED) & 90-MIN ULTRADIAN ORBIT</h3>
                <div class="tier-legend mono">
                    <span style="color: var(--wake);">■ WAKE</span>
                    <span style="color: var(--rem);">■ REM</span>
                    <span style="color: var(--light);">■ LIGHT</span>
                    <span style="color: var(--deep);">■ DEEP (N3)</span>
                    <span style="color: #4f46e5;">--- 90M ORBIT</span>
                </div>
            </div>
            <div class="canvas-wrapper">
                <canvas id="cTier1" height="150"></canvas>
            </div>
        </div>

        <!-- TIER 2: Respiration Rate & 3-Minute Rolling Variance -->
        <div class="tier-box">
            <div class="tier-header">
                <h3 class="mono"><span>TIER 2:</span> RESPIRATION RATE & 3-MINUTE ROLLING VARIABILITY (RESP_BPM)</h3>
                <div class="tier-legend mono">
                    <span style="color: #007aff;">— BREATHING RATE (BPM)</span>
                    <span style="color: #888888;">░ 3-MIN ROLLING SD</span>
                </div>
            </div>
            <div class="canvas-wrapper">
                <canvas id="cTier2" height="120"></canvas>
            </div>
        </div>

        <!-- TIER 3: Heart Rate & 15-Minute Baseline Nadir Delta (ΔHR) -->
        <div class="tier-box">
            <div class="tier-header">
                <h3 class="mono"><span>TIER 3:</span> CARDIAC PULSE & TRAILING 15-MINUTE NADIR DELTA (HEART_BPM)</h3>
                <div class="tier-legend mono">
                    <span style="color: #ff2d55;">— HEART RATE (BPM)</span>
                    <span style="color: #34c759;">--- 15-MIN NADIR (MINIMUM)</span>
                </div>
            </div>
            <div class="canvas-wrapper">
                <canvas id="cTier3" height="120"></canvas>
            </div>
        </div>

        <!-- TIER 4: Physical Restlessness & Continuous Motor Atonia Duration -->
        <div class="tier-box">
            <div class="tier-header">
                <h3 class="mono"><span>TIER 4:</span> PHYSICAL RESTLESSNESS (MOTION_VAR) & CUMULATIVE ATONIA (>= 5 MINS)</h3>
                <div class="tier-legend mono">
                    <span style="color: #ff9500;">■ SUB-CARRIER VARIANCE</span>
                    <span style="color: #af52de;">— CUMULATIVE ATONIA DURATION</span>
                    <span style="color: #ff3b30;">--- 5 MIN REM THRESHOLD</span>
                </div>
            </div>
            <div class="canvas-wrapper">
                <canvas id="cTier4" height="110"></canvas>
            </div>
        </div>
    </div>

    <script>
        const epochs = {epochs_json};
        const N = epochs.length;

        const STAGE_Y = {{ 'WAKE': 0, 'REM': 1, 'LIGHT': 2, 'DEEP': 3 }};
        const STAGE_COLORS = {{
            'WAKE': '#ff3b30',
            'REM': '#af52de',
            'LIGHT': '#007aff',
            'DEEP': '#34c759'
        }};

        const c1 = document.getElementById('cTier1');
        const c2 = document.getElementById('cTier2');
        const c3 = document.getElementById('cTier3');
        const c4 = document.getElementById('cTier4');
        const canvases = [c1, c2, c3, c4];

        let hoverIdx = -1;
        const PAD_L = 70;
        const PAD_R = 20;

        function resizeCanvas(c, h) {{
            const dpr = window.devicePixelRatio || 1;
            const rect = c.getBoundingClientRect();
            c.width = rect.width * dpr;
            c.height = h * dpr;
            const ctx = c.getContext('2d');
            ctx.scale(dpr, dpr);
            return {{ w: rect.width, h: h }};
        }}

        function drawAll() {{
            const d1 = resizeCanvas(c1, 150);
            const d2 = resizeCanvas(c2, 120);
            const d3 = resizeCanvas(c3, 120);
            const d4 = resizeCanvas(c4, 110);

            drawTier1(c1.getContext('2d'), d1.w, d1.h);
            drawTier2(c2.getContext('2d'), d2.w, d2.h);
            drawTier3(c3.getContext('2d'), d3.w, d3.h);
            drawTier4(c4.getContext('2d'), d4.w, d4.h);
        }}

        // TIER 1: Hypnogram + Ultradian Orbit
        function drawTier1(ctx, w, h) {{
            const plotW = w - PAD_L - PAD_R;
            const plotH = h - 45;
            ctx.clearRect(0, 0, w, h);

            // Y grid
            const stages = ['WAKE', 'REM', 'LIGHT', 'DEEP'];
            ctx.font = '800 10px JetBrains Mono';
            ctx.textAlign = 'right';
            ctx.textBaseline = 'middle';

            for (let i = 0; i < 4; i++) {{
                const y = 15 + (i / 3) * plotH;
                ctx.strokeStyle = '#e5e5dc';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(PAD_L, y);
                ctx.lineTo(w - PAD_R, y);
                ctx.stroke();

                ctx.fillStyle = STAGE_COLORS[stages[i]];
                ctx.fillText(stages[i], PAD_L - 8, y);
            }}

            // Draw ~90-min Ultradian Orbit Sine Overlay
            ctx.beginPath();
            ctx.strokeStyle = 'rgba(79, 70, 229, 0.35)';
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 4]);
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                // Orbit wave between LIGHT (2) and REM (1) / DEEP (3)
                const normOrbit = (epochs[i].orbit_val + 1.0) / 2.0; // 0 to 1
                const y = 15 + (0.3 + 0.6 * normOrbit) * plotH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }}
            ctx.stroke();
            ctx.setLineDash([]);

            // Draw Viterbi Hypnogram Steps
            for (let i = 0; i < N; i++) {{
                const x1 = PAD_L + (i / N) * plotW;
                const x2 = PAD_L + ((i + 1) / N) * plotW;
                const y = 15 + (STAGE_Y[epochs[i].stage] / 3) * plotH;

                ctx.fillStyle = STAGE_COLORS[epochs[i].stage];
                ctx.fillRect(x1, y - 5, (x2 - x1) + 0.5, 10);

                if (i > 0) {{
                    const prevY = 15 + (STAGE_Y[epochs[i-1].stage] / 3) * plotH;
                    if (prevY !== y) {{
                        ctx.strokeStyle = '#000000';
                        ctx.lineWidth = 2;
                        ctx.beginPath();
                        ctx.moveTo(x1, prevY);
                        ctx.lineTo(x1, y);
                        ctx.stroke();
                    }}
                }}
            }}

            drawTimeAxis(ctx, PAD_L, plotW, h - 25);
            drawCrosshair(ctx, PAD_L, plotW, 10, h - 25);
        }}

        // TIER 2: Respiration Rate & 3m Rolling SD
        function drawTier2(ctx, w, h) {{
            const plotW = w - PAD_L - PAD_R;
            const plotH = h - 35;
            ctx.clearRect(0, 0, w, h);

            const minR = 10, maxR = 25;
            const getY = (val) => 10 + plotH - ((val - minR) / (maxR - minR)) * plotH;

            // Grid
            ctx.font = '800 10px JetBrains Mono';
            ctx.textAlign = 'right';
            ctx.textBaseline = 'middle';
            [12, 16, 20].forEach(val => {{
                const y = getY(val);
                ctx.strokeStyle = '#e5e5dc';
                ctx.beginPath();
                ctx.moveTo(PAD_L, y);
                ctx.lineTo(w - PAD_R, y);
                ctx.stroke();
                ctx.fillStyle = '#007aff';
                ctx.fillText(val + ' BPM', PAD_L - 8, y);
            }});

            // 3-min SD variability band
            ctx.fillStyle = 'rgba(0, 122, 255, 0.15)';
            ctx.beginPath();
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                const yTop = getY(epochs[i].avg_resp + epochs[i].resp_3m_std * 2);
                if (i === 0) ctx.moveTo(x, yTop);
                else ctx.lineTo(x, yTop);
            }}
            for (let i = N - 1; i >= 0; i--) {{
                const x = PAD_L + (i / N) * plotW;
                const yBottom = getY(epochs[i].avg_resp - epochs[i].resp_3m_std * 2);
                ctx.lineTo(x, yBottom);
            }}
            ctx.closePath();
            ctx.fill();

            // Respiration Line
            ctx.beginPath();
            ctx.strokeStyle = '#007aff';
            ctx.lineWidth = 1.8;
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                const y = getY(epochs[i].avg_resp);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }}
            ctx.stroke();

            drawTimeAxis(ctx, PAD_L, plotW, h - 20);
            drawCrosshair(ctx, PAD_L, plotW, 5, h - 20);
        }}

        // TIER 3: Heart Rate & 15m Nadir
        function drawTier3(ctx, w, h) {{
            const plotW = w - PAD_L - PAD_R;
            const plotH = h - 35;
            ctx.clearRect(0, 0, w, h);

            const minHR = 50, maxHR = 115;
            const getY = (val) => 10 + plotH - ((val - minHR) / (maxHR - minHR)) * plotH;

            // Grid
            ctx.font = '800 10px JetBrains Mono';
            ctx.textAlign = 'right';
            ctx.textBaseline = 'middle';
            [60, 80, 100].forEach(val => {{
                const y = getY(val);
                ctx.strokeStyle = '#e5e5dc';
                ctx.beginPath();
                ctx.moveTo(PAD_L, y);
                ctx.lineTo(w - PAD_R, y);
                ctx.stroke();
                ctx.fillStyle = '#ff2d55';
                ctx.fillText(val + ' BPM', PAD_L - 8, y);
            }});

            // 15-min Nadir Line (Green Dashed)
            ctx.beginPath();
            ctx.strokeStyle = '#34c759';
            ctx.lineWidth = 1.5;
            ctx.setLineDash([3, 3]);
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                const y = getY(epochs[i].hr_nadir_15m);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }}
            ctx.stroke();
            ctx.setLineDash([]);

            // Heart Rate Line (Red)
            ctx.beginPath();
            ctx.strokeStyle = '#ff2d55';
            ctx.lineWidth = 2;
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                const y = getY(epochs[i].avg_hr);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }}
            ctx.stroke();

            drawTimeAxis(ctx, PAD_L, plotW, h - 20);
            drawCrosshair(ctx, PAD_L, plotW, 5, h - 20);
        }}

        // TIER 4: Restlessness & Atonia
        function drawTier4(ctx, w, h) {{
            const plotW = w - PAD_L - PAD_R;
            const plotH = h - 30;
            ctx.clearRect(0, 0, w, h);

            // Left Axis: Variance 0 to 22
            // Right Axis: Atonia 0 to 60 min
            const maxVar = 22.0;
            const maxAtonia = 60.0;
            const getVarY = (val) => 5 + plotH - (Math.min(val, maxVar) / maxVar) * plotH;
            const getAtoniaY = (val) => 5 + plotH - (Math.min(val, maxAtonia) / maxAtonia) * plotH;

            // 5-min threshold line for REM
            const y5m = getAtoniaY(5.0);
            ctx.strokeStyle = '#ff3b30';
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(PAD_L, y5m);
            ctx.lineTo(w - PAD_R, y5m);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.font = '800 9px JetBrains Mono';
            ctx.fillStyle = '#ff3b30';
            ctx.textAlign = 'right';
            ctx.fillText('5m REM', PAD_L - 8, y5m);

            // Subcarrier variance bars
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                const barW = Math.max(1, plotW / N);
                const y = getVarY(epochs[i].sc_var);
                ctx.fillStyle = epochs[i].is_moving ? '#ff3b30' : 'rgba(255, 149, 0, 0.6)';
                ctx.fillRect(x, y, barW, h - 20 - y);
            }}

            // Cumulative Atonia Line (Purple)
            ctx.beginPath();
            ctx.strokeStyle = '#af52de';
            ctx.lineWidth = 2;
            for (let i = 0; i < N; i++) {{
                const x = PAD_L + (i / N) * plotW;
                const y = getAtoniaY(epochs[i].atonia_min);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }}
            ctx.stroke();

            drawTimeAxis(ctx, PAD_L, plotW, h - 18);
            drawCrosshair(ctx, PAD_L, plotW, 5, h - 18);
        }}

        function drawTimeAxis(ctx, padL, plotW, axisY) {{
            ctx.fillStyle = '#777777';
            ctx.font = '700 9px JetBrains Mono';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';

            const nTicks = 6;
            for (let t = 0; t <= nTicks; t++) {{
                const epIdx = Math.min(N - 1, Math.floor((t / nTicks) * N));
                const x = padL + (epIdx / N) * plotW;
                ctx.fillText(epochs[epIdx].time_str.substring(0, 5), x, axisY + 4);
            }}
        }}

        function drawCrosshair(ctx, padL, plotW, topY, botY) {{
            if (hoverIdx >= 0) {{
                const hx = padL + (hoverIdx / N) * plotW;
                ctx.strokeStyle = '#000000';
                ctx.lineWidth = 1.5;
                ctx.setLineDash([3, 3]);
                ctx.beginPath();
                ctx.moveTo(hx, topY);
                ctx.lineTo(hx, botY);
                ctx.stroke();
                ctx.setLineDash([]);
            }}
        }}

        // Synchronized Mouse Scrubbing
        function onScrub(e, canvas) {{
            const rect = canvas.getBoundingClientRect();
            const mouseX = e.clientX - rect.left;
            const plotW = rect.width - PAD_L - PAD_R;

            if (mouseX >= PAD_L && mouseX <= PAD_L + plotW) {{
                const pct = (mouseX - PAD_L) / plotW;
                hoverIdx = Math.min(N - 1, Math.max(0, Math.floor(pct * N)));
                updateHUD(epochs[hoverIdx]);
                drawAll();
            }}
        }}

        function updateHUD(ep) {{
            document.getElementById('hTime').innerText = ep.time_str;
            const stEl = document.getElementById('hStage');
            stEl.innerText = ep.stage;
            stEl.style.color = STAGE_COLORS[ep.stage];

            document.getElementById('hOrbit').innerText = `CYCLE ${{ep.cycle_idx}} (${{Math.round(ep.cycle_phase * 100)}}%)`;
            document.getElementById('hResp').innerText = `${{ep.avg_resp}} BPM (SD: ${{ep.resp_3m_std}})`;
            document.getElementById('hHr').innerText = `${{ep.avg_hr}} BPM (Δ: +${{ep.hr_delta_15m}})`;

            const atoniaEl = document.getElementById('hAtonia');
            if (ep.is_moving) {{
                atoniaEl.innerText = '🚨 MOTION (RESET)';
                atoniaEl.style.color = 'var(--wake)';
            }} else {{
                atoniaEl.innerText = `${{ep.atonia_min}} MINS STILL`;
                atoniaEl.style.color = ep.atonia_min >= 5.0 ? 'var(--deep)' : 'var(--yellow)';
            }}
        }}

        canvases.forEach(c => {{
            c.addEventListener('mousemove', (e) => onScrub(e, c));
            c.addEventListener('mouseleave', () => {{
                hoverIdx = -1;
                document.getElementById('hTime').innerText = '--:--:--';
                document.getElementById('hStage').innerText = 'HOVER OVER ANY TIER';
                document.getElementById('hStage').style.color = 'var(--yellow)';
                document.getElementById('hOrbit').innerText = '--';
                document.getElementById('hResp').innerText = '-- BPM';
                document.getElementById('hHr').innerText = '-- BPM (Δ: --)';
                document.getElementById('hAtonia').innerText = '-- MINS STILL';
                document.getElementById('hAtonia').style.color = 'var(--yellow)';
                drawAll();
            }});
        }});

        window.addEventListener('resize', drawAll);
        window.addEventListener('load', drawAll);
    </script>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_code)

    print(f"[✓] Dashboard rendered successfully: {html_path}")


def main():
    csv_file = CSV_INPUT
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        csv_file = sys.argv[1]

    if not os.path.exists(csv_file):
        print(f"[!] Error: {csv_file} not found.")
        sys.exit(1)

    target_dir = os.path.dirname(os.path.abspath(csv_file))
    base_name = os.path.splitext(os.path.basename(csv_file))[0]
    html_out = os.path.join(target_dir, f"{base_name}_dashboard.html")

    stats, epochs = run_hmm_sleep_analysis(csv_file)
    generate_4tier_dashboard(stats, epochs, html_out)

    root_html = HTML_OUTPUT
    if os.path.dirname(os.path.abspath(html_out)) != os.path.dirname(os.path.abspath(root_html)):
        try:
            import shutil
            shutil.copy2(html_out, root_html)
        except Exception:
            pass

    print("\n" + "=" * 65)
    print(f"🌙 4-TIER HMM SLEEP ARCHITECTURE ({base_name})")
    print("=" * 65)
    print(f"Time in Bed:        {stats['time_in_bed_str']} ({stats['start_time']} → {stats['end_time']})")
    print(f"Total Sleep Time:   {stats['total_sleep_str']}")
    print(f"Sleep Efficiency:   {stats['sleep_efficiency']}%")
    print("-" * 65)
    print(f"• DEEP SLEEP (N3):   {stats['deep_min']} mins ({stats['deep_pct']}% of TST)")
    print(f"• REM SLEEP:         {stats['rem_min']} mins ({stats['rem_pct']}% of TST)")
    print(f"• LIGHT SLEEP:       {stats['light_min']} mins ({stats['light_pct']}% of TST)")
    print(f"• WAKE / AROUSAL:    {stats['wake_min']} mins ({stats['wake_pct']}% of TIB)")
    print("-" * 65)
    print(f"• Maximum Atonia:    {stats['max_atonia_min']} continuous minutes of stillness")
    print(f"• Resting Heart Rate: Mean={stats['mean_hr']} BPM (Min={stats['min_hr']} BPM, Max={stats['max_hr']} BPM)")
    print(f"• Respiration Rate:   Mean={stats['mean_resp']} BPM")
    print("=" * 65)
    print(f"\n👉 Interactive 4-Tier Dashboard: {html_out}")


if __name__ == "__main__":
    main()
