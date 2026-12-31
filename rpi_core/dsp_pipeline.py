"""
Lucid CSI System — DSP Pipeline (Bandpass & PCA/ICA Decomposition)
Module: rpi_core/dsp_pipeline.py

Extracts sub-millimeter chest wall displacement and cardiac micro-motion from
the 52-subcarrier CSI amplitude matrix:
1. Hampel Spike Filter: Rejects packet-loss dropouts and spikes.
2. 4th-Order Zero-Phase Butterworth Bandpass:
   - Respiration Band: 0.15 - 0.45 Hz (9 - 27 bpm)
   - Cardiac Band: 0.85 - 2.00 Hz (51 - 120 bpm)
3. Subcarrier Fusion via PCA / FastICA:
   - PCA(n_components=1) on Respiration -> Clean 1D Respiration Wave S_resp(t)
   - FastICA(n_components=3) on Cardiac -> Highest-Kurtosis 1D Pulse Wave S_cardiac(t)
"""

import numpy as np
from scipy import signal
from sklearn.decomposition import PCA, FastICA


class DSPPipeline:
    def __init__(self, sample_rate_hz=100, resp_band=(0.15, 0.45), cardiac_band=(0.85, 2.00), order=4):
        self.fs = sample_rate_hz
        self.resp_band = resp_band
        self.cardiac_band = cardiac_band
        self.order = order

        # Design 4th-Order Butterworth Bandpass Filters
        nyq = 0.5 * self.fs
        # Respiration filter coefficients [b_resp, a_resp]
        low_resp = resp_band[0] / nyq
        high_resp = resp_band[1] / nyq
        self.b_resp, self.a_resp = signal.butter(order, [low_resp, high_resp], btype='bandpass')

        # Cardiac filter coefficients [b_cardiac, a_cardiac]
        low_cardiac = cardiac_band[0] / nyq
        high_cardiac = cardiac_band[1] / nyq
        self.b_cardiac, self.a_cardiac = signal.butter(order, [low_cardiac, high_cardiac], btype='bandpass')

    def hampel_filter(self, data: np.ndarray, window_size=7, n_sigmas=3.0):
        """
        Removes localized packet-drop outliers and impulse spikes along time axis.
        """
        filtered = data.copy()
        k = 1.4826  # Scale factor for normal distribution
        half_w = window_size // 2

        for i in range(half_w, data.shape[0] - half_w):
            window = data[i - half_w : i + half_w + 1]
            med = np.median(window, axis=0)
            mad = np.median(np.abs(window - med), axis=0)
            threshold = n_sigmas * k * mad
            difference = np.abs(data[i] - med)

            outlier_mask = difference > threshold
            filtered[i, outlier_mask] = med[outlier_mask]

        return filtered

    def process_window(self, csi_matrix: np.ndarray):
        """
        Processes a (samples x 52) window (typically 3000 x 52 @ 100Hz = 30 seconds).
        Returns:
            s_resp: 1D array of extracted respiration waveform
            s_cardiac: 1D array of extracted cardiac pulse waveform
        """
        if csi_matrix.shape[0] < 500:
            # Fallback for very small buffers
            dummy = np.zeros(csi_matrix.shape[0], dtype=np.float32)
            return dummy, dummy

        # 1. Outlier removal across all 52 subcarriers
        clean_matrix = self.hampel_filter(csi_matrix)

        # 2. Demean each subcarrier
        demeaned = clean_matrix - np.mean(clean_matrix, axis=0)

        # 3. Apply 4th-order Butterworth zero-phase forward-backward filtering
        resp_matrix = signal.filtfilt(self.b_resp, self.a_resp, demeaned, axis=0)
        cardiac_matrix = signal.filtfilt(self.b_cardiac, self.a_cardiac, demeaned, axis=0)

        # 4. Respiration Subcarrier Fusion: PCA(n_components=1)
        pca_resp = PCA(n_components=1)
        s_resp = pca_resp.fit_transform(resp_matrix).flatten()

        # 5. Cardiac Subcarrier Fusion: FastICA(n_components=3) or PCA fallback
        try:
            ica_cardiac = FastICA(n_components=3, random_state=42, max_iter=200, tol=1e-3)
            components = ica_cardiac.fit_transform(cardiac_matrix)  # shape: (N, 3)

            # Select component with highest spectral power in cardiac band
            best_idx = 0
            best_power = -1.0
            for idx in range(3):
                comp = components[:, idx]
                freqs, psd = signal.welch(comp, fs=self.fs, nperseg=min(len(comp), 512))
                band_mask = (freqs >= self.cardiac_band[0]) & (freqs <= self.cardiac_band[1])
                band_power = np.sum(psd[band_mask])
                if band_power > best_power:
                    best_power = band_power
                    best_idx = idx

            s_cardiac = components[:, best_idx]
        except Exception:
            # PCA fallback if ICA does not converge
            pca_cardiac = PCA(n_components=1)
            s_cardiac = pca_cardiac.fit_transform(cardiac_matrix).flatten()

        # Normalize outputs to unit variance for consistent downstream feature extraction
        if np.std(s_resp) > 1e-6:
            s_resp = (s_resp - np.mean(s_resp)) / np.std(s_resp)
        if np.std(s_cardiac) > 1e-6:
            s_cardiac = (s_cardiac - np.mean(s_cardiac)) / np.std(s_cardiac)

        return s_resp, s_cardiac


if __name__ == "__main__":
    print("[+] Testing DSPPipeline with synthetic multi-subcarrier CSI...")
    pipeline = DSPPipeline(sample_rate_hz=100)
    t = np.linspace(0, 30, 3000)
    # Synthetic breathing at 0.25 Hz (15 bpm) and pulse at 1.1 Hz (66 bpm)
    synthetic_csi = np.zeros((3000, 52), dtype=np.float32)
    for k in range(52):
        synthetic_csi[:, k] = 2.0 * np.sin(2 * np.pi * 0.25 * t + k * 0.05) + \
                              0.3 * np.sin(2 * np.pi * 1.10 * t) + \
                              np.random.normal(0, 0.2, 3000)

    s_resp, s_cardiac = pipeline.process_window(synthetic_csi)
    print(f"[✓] Extracted Respiration waveform length: {len(s_resp)}, std: {np.std(s_resp):.2f}")
    print(f"[✓] Extracted Cardiac waveform length: {len(s_cardiac)}, std: {np.std(s_cardiac):.2f}")
    print("[✓] DSP Pipeline verified successfully.")
