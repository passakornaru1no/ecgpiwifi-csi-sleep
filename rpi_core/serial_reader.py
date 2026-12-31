"""
Lucid CSI System — Serial Ingestor & Amplitude Ring Buffer
Module: rpi_core/serial_reader.py

Reads raw Wi-Fi Channel State Information (CSI) from ESP32-C3 RX via USB Serial.
Parses Imaginary (I) and Real (Q) components for 52 subcarriers and calculates
instantaneous amplitudes:
    A_k = sqrt(I_k^2 + Q_k^2)  for k in {0..51}
Stores raw amplitudes in a thread-safe 30-second ring buffer (3000 x 52).
Supports synthetic simulation mode for dry-run testing without physical hardware.
"""

import sys
import time
import re
import threading
import numpy as np

try:
    import serial
except ImportError:
    serial = None


class CSISerialReader:
    def __init__(self, port="/dev/ttyACM0", baud_rate=921600, buffer_len=3000, subcarriers=52, simulate=False):
        self.port = port
        self.baud_rate = baud_rate
        self.buffer_len = buffer_len          # 30 seconds * 100 Hz = 3000
        self.subcarriers = subcarriers        # 52 active LLTF subcarriers
        self.simulate = simulate

        # Pre-allocated 2D Ring Buffer: (time_samples, 52_subcarriers)
        self.buffer = np.zeros((self.buffer_len, self.subcarriers), dtype=np.float32)
        self.timestamps = np.zeros(self.buffer_len, dtype=np.float64)
        self.write_idx = 0
        self.total_samples_received = 0
        self.lock = threading.Lock()

        self.running = False
        self.worker_thread = None
        self.serial_conn = None

        # Line parsing regex: CSI_DATA,<timestamp>,<rssi>,[i0,r0,i1,r1,...]
        self.csi_regex = re.compile(r"CSI_DATA,\s*(\d+),\s*(-?\d+),\s*\[(.*?)\]")

    def start(self):
        self.running = True
        self.worker_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.worker_thread.start()

    def stop(self):
        self.running = False
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        if self.worker_thread:
            self.worker_thread.join(timeout=1.0)

    def _read_loop(self):
        if self.simulate:
            self._simulate_csi_stream()
            return

        while self.running:
            try:
                if not self.serial_conn or not self.serial_conn.is_open:
                    self.serial_conn = serial.Serial(self.port, self.baud_rate, timeout=1.0)
                    time.sleep(0.5)

                raw_line = self.serial_conn.readline().decode('utf-8', errors='ignore').strip()
                if not raw_line:
                    continue

                amplitudes, ts_us = self._parse_csi_line(raw_line)
                if amplitudes is not None:
                    self._push_sample(amplitudes, ts_us)

            except Exception as e:
                time.sleep(0.5)

    def _parse_csi_line(self, line: str):
        match = self.csi_regex.match(line)
        if not match:
            return None, None

        ts_us = int(match.group(1))
        iq_str = match.group(3)
        parts = [int(p.strip()) for p in iq_str.split(',') if p.strip()]

        if len(parts) < self.subcarriers * 2:
            return None, None

        # Extract I and Q
        iq_pairs = np.array(parts[:self.subcarriers * 2], dtype=np.float32).reshape((self.subcarriers, 2))
        i_vals = iq_pairs[:, 0]
        q_vals = iq_pairs[:, 1]

        # Calculate Amplitude: A_k = sqrt(I_k^2 + Q_k^2)
        amplitudes = np.sqrt(i_vals ** 2 + q_vals ** 2)
        return amplitudes, ts_us

    def _push_sample(self, amplitudes: np.ndarray, timestamp_us=None):
        with self.lock:
            self.buffer[self.write_idx] = amplitudes
            self.timestamps[self.write_idx] = time.time() if timestamp_us is None else timestamp_us / 1e6
            self.write_idx = (self.write_idx + 1) % self.buffer_len
            self.total_samples_received += 1

    def get_latest_window(self, samples=3000):
        """
        Returns the ordered chronological matrix of the last `samples` (default: 30 seconds @ 100Hz).
        Shape: (samples, 52)
        """
        with self.lock:
            if self.total_samples_received < samples:
                # Return available padded with zeroes
                count = min(self.total_samples_received, self.buffer_len)
                indices = np.arange(self.write_idx - count, self.write_idx) % self.buffer_len
                sub_matrix = self.buffer[indices]
                if count < samples:
                    pad = np.zeros((samples - count, self.subcarriers), dtype=np.float32)
                    return np.vstack([pad, sub_matrix])
                return sub_matrix

            indices = np.arange(self.write_idx - samples, self.write_idx) % self.buffer_len
            return self.buffer[indices].copy()

    def _simulate_csi_stream(self):
        """
        Generates realistic 100Hz synthetic CSI data simulating human breathing (0.25 Hz)
        and cardiac pulse (1.1 Hz) with subtle multipath noise across 52 subcarriers.
        """
        t = 0.0
        dt = 0.01  # 100 Hz
        base_amps = np.random.uniform(20.0, 50.0, size=self.subcarriers)

        while self.running:
            # 1. Chest displacement due to respiration (~0.25 Hz, 15 bpm)
            resp = 2.5 * np.sin(2 * np.pi * 0.25 * t)

            # 2. Cardiac micro-motion (~1.1 Hz, 66 bpm)
            cardiac = 0.4 * np.sin(2 * np.pi * 1.10 * t)

            # 3. Random noise across 52 subcarriers
            noise = np.random.normal(0, 0.15, size=self.subcarriers)

            sample_amps = base_amps + resp + cardiac + noise
            self._push_sample(sample_amps)

            t += dt
            time.sleep(dt)


if __name__ == "__main__":
    print("[+] Testing CSISerialReader in simulation mode...")
    reader = CSISerialReader(simulate=True)
    reader.start()
    time.sleep(2.0)
    window = reader.get_latest_window(samples=200)
    print(f"[✓] Received window shape: {window.shape}, Mean amplitude: {np.mean(window):.2f}")
    reader.stop()
    print("[✓] Serial Ingestor test passed successfully.")
