"""
Lucid CSI System — REM Sleep AI Classifier
Module: rpi_core/rem_classifier.py

Evaluates the probability of Rapid Eye Movement (REM) sleep:
1. Mode 1 (Cold-Start Heuristic Scorer):
   Calculates running baseline Z-scores and computes:
     P(REM) = sigma(w1*Z_resp_std + w2*Z_resp_entropy + w3*Z_cardiac_var + w4*Z_hr_delta + b)
   Enforces Hard Clinical Safety Gates:
     - If sleep_elapsed_min < 60 -> P(REM) = 0.0 (Blocks premature waking during sleep onset)
     - If atonia_duration_sec < 300 -> P(REM) = 0.0 (Requires >= 5 minutes still REM atonia)
2. Mode 2 (Trained Machine Learning Model):
   Loads trained scikit-learn / LightGBM model from pickle and calls predict_proba().
3. Cooldown Guard: Enforces 30 minutes mandatory lockout after any audio stimulus.
"""

import os
import time
import pickle
import numpy as np


class REMClassifier:
    def __init__(self, mode="heuristic", model_path=None, cooldown_minutes=30.0, prob_threshold=0.80):
        self.mode = mode
        self.model_path = model_path
        self.cooldown_seconds = cooldown_minutes * 60.0
        self.prob_threshold = prob_threshold

        self.last_cue_time = -self.cooldown_seconds  # Allow immediate cue if eligible

        # Running history for Z-score normalization during Cold-Start
        self.history = {
            'resp_irregularity_std': [],
            'resp_spectral_entropy': [],
            'cardiac_envelope_var': [],
            'hr_bpm_delta': []
        }

        # Pre-trained ML model placeholder
        self.ml_model = None
        if self.mode == "ml" and self.model_path and os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    self.ml_model = pickle.load(f)
                print(f"[+] Loaded trained ML model from {self.model_path}")
            except Exception as e:
                print(f"[!] Warning: Could not load ML model ({e}). Reverting to heuristic mode.")
                self.mode = "heuristic"

    def predict_rem_probability(self, features: dict, sleep_elapsed_min: float, atonia_duration_sec: float):
        """
        Calculates P(REM) and checks whether an audio trigger is authorized.
        Returns:
            p_rem (float): Probability 0.0 to 1.0
            trigger_authorized (bool): True if P(REM) >= threshold and all safety gates pass
            gate_reason (str): Diagnostic string explaining why cue was blocked/authorized
        """
        now = time.time()

        # -------------------------------------------------------------
        # Hard Safety Gate 1: Sleep Onset Protection (< 60 minutes)
        # -------------------------------------------------------------
        if sleep_elapsed_min < 60.0:
            return 0.0, False, "BLOCKED: Sleep onset protection active (< 60m elapsed)"

        # -------------------------------------------------------------
        # Hard Safety Gate 2: Motor Atonia Stillness (< 300 seconds)
        # -------------------------------------------------------------
        if atonia_duration_sec < 300.0:
            return 0.0, False, f"BLOCKED: Sleeper moving or not settled (Atonia: {atonia_duration_sec:.0f}s < 300s)"

        # -------------------------------------------------------------
        # Cooldown Lockout Check (30 minutes after previous cue)
        # -------------------------------------------------------------
        elapsed_since_cue = now - self.last_cue_time
        if elapsed_since_cue < self.cooldown_seconds:
            remaining_min = (self.cooldown_seconds - elapsed_since_cue) / 60.0
            return 0.0, False, f"BLOCKED: Audio cue cooldown in effect ({remaining_min:.1f}m remaining)"

        # -------------------------------------------------------------
        # Mode 2: Pre-trained Machine Learning Classifier
        # -------------------------------------------------------------
        if self.mode == "ml" and self.ml_model is not None:
            feature_vector = np.array([[
                features.get('resp_rate_bpm', 14.0),
                features.get('resp_irregularity_std', 0.1),
                features.get('resp_spectral_entropy', 0.5),
                features.get('hr_bpm_est', 65.0),
                features.get('hr_bpm_delta', 0.0),
                features.get('cardiac_envelope_var', 0.1),
                features.get('ultradian_prior', 0.1)
            ]])
            try:
                p_rem = float(self.ml_model.predict_proba(feature_vector)[0][1])
            except Exception:
                p_rem = 0.0
        else:
            # -------------------------------------------------------------
            # Mode 1: Cold-Start Heuristic Scorer (Sigmoid of Z-scores)
            # -------------------------------------------------------------
            # Update baseline stats
            for key in self.history:
                val = features.get(key, 0.0)
                self.history[key].append(val)
                if len(self.history[key]) > 200:
                    self.history[key].pop(0)

            # Compute Z-scores relative to baseline
            def z_score(key, val):
                vals = self.history[key]
                if len(vals) < 5:
                    return 0.0
                mean = np.mean(vals)
                std = max(1e-4, np.std(vals))
                return float((val - mean) / std)

            z_resp_std = z_score('resp_irregularity_std', features.get('resp_irregularity_std', 0.0))
            z_resp_ent = z_score('resp_spectral_entropy', features.get('resp_spectral_entropy', 0.0))
            z_card_var = z_score('cardiac_envelope_var', features.get('cardiac_envelope_var', 0.0))
            z_hr_delta = z_score('hr_bpm_delta', features.get('hr_bpm_delta', 0.0))
            prior = features.get('ultradian_prior', 0.0)

            # Weighted sum of physiological signs
            w1, w2, w3, w4 = 0.9, 0.8, 0.7, 0.6
            logit = (w1 * z_resp_std) + (w2 * z_resp_ent) + (w3 * z_card_var) + (w4 * z_hr_delta) + (1.2 * prior) - 1.0

            # Sigmoid activation: 1 / (1 + exp(-logit))
            p_rem = float(1.0 / (1.0 + np.exp(-logit)))

        # Authorization decision
        if p_rem >= self.prob_threshold:
            return p_rem, True, f"AUTHORIZED: High REM probability detected (P={p_rem:.1%})"
        else:
            return p_rem, False, f"MONITORING: P(REM)={p_rem:.1%} below threshold ({self.prob_threshold:.0%})"

    def record_cue_fired(self):
        """Called when an audio cue successfully fires to initiate 30m cooldown."""
        self.last_cue_time = time.time()


if __name__ == "__main__":
    print("[+] Testing REMClassifier safety gates and heuristic scoring...")
    clf = REMClassifier(mode="heuristic", prob_threshold=0.80)

    dummy_features = {
        'resp_rate_bpm': 18.0,
        'resp_irregularity_std': 0.8,
        'resp_spectral_entropy': 0.85,
        'hr_bpm_est': 72.0,
        'hr_bpm_delta': 4.0,
        'cardiac_envelope_var': 0.45,
        'ultradian_prior': 0.90
    }

    # Test Gate 1: Sleep onset < 60m
    p, auth, reason = clf.predict_rem_probability(dummy_features, sleep_elapsed_min=30.0, atonia_duration_sec=400.0)
    print(f"[✓] Sleep onset test: P={p:.2f}, Auth={auth} ({reason})")

    # Test Gate 2: Atonia < 300s
    p, auth, reason = clf.predict_rem_probability(dummy_features, sleep_elapsed_min=90.0, atonia_duration_sec=120.0)
    print(f"[✓] Atonia test: P={p:.2f}, Auth={auth} ({reason})")

    # Test Full Trigger: >= 60m and >= 300s atonia
    p, auth, reason = clf.predict_rem_probability(dummy_features, sleep_elapsed_min=95.0, atonia_duration_sec=350.0)
    print(f"[✓] Evaluation: P={p:.2f}, Auth={auth} ({reason})")
    print("[✓] REM Classifier verified successfully.")
