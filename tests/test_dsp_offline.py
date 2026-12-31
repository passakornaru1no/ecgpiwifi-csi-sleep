"""Offline synthetic DSP verification for ECGpiwifi (zero personal recordings)."""
import unittest
import numpy as np
from scipy.signal import butter, filtfilt


class TestCSIBandsOffline(unittest.TestCase):
    def test_respiration_and_bcg_bandpass_separation(self):
        fs = 100.0
        t = np.arange(0, 30.0, 1.0 / fs)
        # Synthetic 0.25 Hz respiration (15 bpm) + 1.1 Hz cardiac BCG (66 bpm)
        sig = 1.0 * np.sin(2 * np.pi * 0.25 * t) + 0.3 * np.sin(2 * np.pi * 1.10 * t)
        b_resp, a_resp = butter(4, [0.15 / (fs / 2), 0.45 / (fs / 2)], btype="band")
        b_bcg, a_bcg = butter(4, [0.85 / (fs / 2), 2.00 / (fs / 2)], btype="band")
        resp = filtfilt(b_resp, a_resp, sig)
        bcg = filtfilt(b_bcg, a_bcg, sig)
        self.assertGreater(np.std(resp), 0.5)
        self.assertGreater(np.std(bcg), 0.15)

    def test_four_state_viterbi_transition_matrix_stochastic(self):
        # 4-state sleep HMM (Wake, Light, Deep, REM) row-stochastic check
        A = np.array([
            [0.85, 0.12, 0.01, 0.02],
            [0.05, 0.80, 0.10, 0.05],
            [0.01, 0.09, 0.88, 0.02],
            [0.04, 0.10, 0.01, 0.85],
        ])
        self.assertTrue(np.allclose(A.sum(axis=1), 1.0))


if __name__ == "__main__":
    unittest.main()
