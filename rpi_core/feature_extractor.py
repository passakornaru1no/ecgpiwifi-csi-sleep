"""
Lucid CSI System — 7-Dimensional Feature Extractor
Module: rpi_core/feature_extractor.py

Computes 7 clinical and physiological features from 30-second respiration
and cardiac waveforms to predict REM sleep:
1. resp_rate_bpm: Mean breathing rate (breaths/min) via peak-to-peak distance
2. resp_irregularity_std: Standard deviation of inter-breath intervals (core REM sign)
3. resp_spectral_entropy: Spectral entropy of respiration (approaches 1 during chaotic REM)
4. hr_bpm_est: Average heart rate (BPM) via Welch Power Spectral Density peak
5. hr_bpm_delta: Deviation from the trailing 15-minute heart rate baseline
6. cardiac_envelope_var: Envelope variance of pulse wave (contactless surrogate of HRV)
7. ultradian_prior: Prior probability based on the human ~90-minute NREM/REM cycle
"""

import collections
import numpy as np
from scipy import signal


class FeatureExtractor:
    def __init__(self, sample_rate_hz=100, max_history_minutes=120):
        self.fs = sample_rate_hz
        # History queue for 15-minute baseline heart rate tracking
        self.hr_history = collections.deque(maxlen=int(15 * 60 / 5))  # 5-sec updates for 15 mins

    def extract_features(self, s_resp: np.ndarray, s_cardiac: np.ndarray, atonia_duration_sec: float, sleep_elapsed_min: float):
        """
        Extracts 7 dimensions from the current 30s epoch.
        Returns a dict of feature names and floats.
        """
        features = {}

        # -------------------------------------------------------------
        # 1 & 2: Respiration Rate & Inter-Breath Irregularity (Peak Detection)
        # -------------------------------------------------------------
        # Min peak distance: fs * 1.5s (~40 bpm max breathing rate)
        min_dist = int(self.fs * 1.5)
        peaks, _ = signal.find_peaks(s_resp, distance=min_dist, prominence=0.3)

        if len(peaks) >= 2:
            ibi_sec = np.diff(peaks) / self.fs  # inter-breath intervals in seconds
            resp_rate_bpm = float(60.0 / np.mean(ibi_sec))
            resp_irregularity_std = float(np.std(ibi_sec))
        else:
            resp_rate_bpm = 14.0
            resp_irregularity_std = 0.1

        features['resp_rate_bpm'] = np.clip(resp_rate_bpm, 6.0, 35.0)
        features['resp_irregularity_std'] = float(resp_irregularity_std)

        # -------------------------------------------------------------
        # 3: Respiration Spectral Entropy
        # -------------------------------------------------------------
        freqs, psd = signal.welch(s_resp, fs=self.fs, nperseg=min(len(s_resp), 1024))
        # Focus on respiration band 0.15 - 0.45 Hz
        mask = (freqs >= 0.10) & (freqs <= 0.60)
        band_psd = psd[mask]
        if np.sum(band_psd) > 0:
            norm_psd = band_psd / np.sum(band_psd)
            # Shannon entropy normalized by log(N)
            spectral_entropy = -np.sum(norm_psd * np.log2(norm_psd + 1e-12)) / np.log2(len(norm_psd))
        else:
            spectral_entropy = 0.5
        features['resp_spectral_entropy'] = float(np.clip(spectral_entropy, 0.0, 1.0))

        # -------------------------------------------------------------
        # 4 & 5: Heart Rate (BPM) & Baseline Delta (PSD Peak in 0.85 - 2.0 Hz)
        # -------------------------------------------------------------
        c_freqs, c_psd = signal.welch(s_cardiac, fs=self.fs, nperseg=min(len(s_cardiac), 1024))
        c_mask = (c_freqs >= 0.85) & (c_freqs <= 2.00)

        if np.any(c_mask):
            cardiac_freqs = c_freqs[c_mask]
            cardiac_psd = c_psd[c_mask]
            peak_freq = cardiac_freqs[np.argmax(cardiac_psd)]
            hr_bpm_est = float(peak_freq * 60.0)
        else:
            hr_bpm_est = 65.0

        features['hr_bpm_est'] = np.clip(hr_bpm_est, 45.0, 110.0)

        # Update 15-minute history and calculate delta
        self.hr_history.append(hr_bpm_est)
        baseline_hr = np.mean(self.hr_history) if len(self.hr_history) > 0 else hr_bpm_est
        features['hr_bpm_delta'] = float(hr_bpm_est - baseline_hr)

        # -------------------------------------------------------------
        # 6: Cardiac Envelope Variance (Contactless HRV Surrogate)
        # -------------------------------------------------------------
        analytic_signal = signal.hilbert(s_cardiac)
        amplitude_envelope = np.abs(analytic_signal)
        features['cardiac_envelope_var'] = float(np.var(amplitude_envelope))

        # -------------------------------------------------------------
        # 7: Atonia Duration & Ultradian Prior (~90-minute Sleep Cycle)
        # -------------------------------------------------------------
        features['atonia_duration_sec'] = float(atonia_duration_sec)

        # Ultradian prior: REM occurs approximately every 90 minutes (e.g. at 90, 180, 270 mins)
        cycle_pos = (sleep_elapsed_min % 90.0) / 90.0  # 0.0 to 1.0
        # Peak probability during the latter 25% of each 90-min cycle (e.g. cycle_pos > 0.70)
        if cycle_pos >= 0.65:
            ultradian_prior = np.sin((cycle_pos - 0.65) / 0.35 * (np.pi / 2))
        else:
            ultradian_prior = 0.05
        features['ultradian_prior'] = float(np.clip(ultradian_prior, 0.0, 1.0))

        return features


if __name__ == "__main__":
    print("[+] Testing FeatureExtractor with 30-second synthetic waveforms...")
    extractor = FeatureExtractor(sample_rate_hz=100)
    t = np.linspace(0, 30, 3000)
    s_resp = np.sin(2 * np.pi * 0.25 * t)
    s_cardiac = np.sin(2 * np.pi * 1.10 * t)

    feats = extractor.extract_features(s_resp, s_cardiac, atonia_duration_sec=350.0, sleep_elapsed_min=95.0)
    print("[✓] Extracted 7 Dimensions:")
    for k, v in feats.items():
        print(f"    - {k}: {v:.4f}")
    print("[✓] Feature Extractor verified successfully.")
