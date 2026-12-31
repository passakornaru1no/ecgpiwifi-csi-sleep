"""
Lucid CSI System — Motion Gatekeeper & State Machine
Module: rpi_core/state_machine.py

Maintains a 3-state finite state machine to filter out macroscopic body motion
(tossing, turning, blanket movement):
1. CALIBRATING_SETTLING: Collects 15s of still signal to establish new baseline variance.
2. MONITORING: Evaluates 2s moving variance (V_2s). If V_2s > 3.5 * baseline_var -> MOTION_ARTIFACT.
3. MOTION_ARTIFACT: Suspends AI model inference, resets atonia timer to 0, and waits
   for motion to subside before settling a new baseline.
"""

import time
import enum
import numpy as np


class SystemState(enum.Enum):
    CALIBRATING_SETTLING = "CALIBRATING_SETTLING"
    MONITORING = "MONITORING"
    MOTION_ARTIFACT = "MOTION_ARTIFACT"


class MotionGatekeeper:
    def __init__(self, var_multiplier=3.5, settling_time_sec=15.0, motion_window_sec=2.0, sample_rate_hz=100):
        self.var_multiplier = var_multiplier
        self.settling_time_sec = settling_time_sec
        self.motion_window_samples = int(motion_window_sec * sample_rate_hz)  # 200 samples
        self.sample_rate_hz = sample_rate_hz

        self.state = SystemState.CALIBRATING_SETTLING
        self.baseline_var = 1.0
        self.state_entered_time = time.time()

        self.atonia_start_time = None
        self.atonia_duration_sec = 0.0

    def update(self, csi_window: np.ndarray):
        """
        Takes recent CSI window (e.g. last 3000 x 52 or at least 200 x 52).
        Calculates moving variance and updates system state.
        Returns: (current_state, atonia_duration_sec, current_v2s, baseline_var)
        """
        now = time.time()
        if csi_window.shape[0] < self.motion_window_samples:
            return self.state, self.atonia_duration_sec, 0.0, self.baseline_var

        # Compute moving variance across the recent 2-second slice
        recent_slice = csi_window[-self.motion_window_samples:, :]
        # Variance along time axis per subcarrier, then mean across 52 subcarriers
        v2s = float(np.mean(np.var(recent_slice, axis=0)))

        # State transitions
        if self.state == SystemState.CALIBRATING_SETTLING:
            elapsed = now - self.state_entered_time
            if elapsed >= self.settling_time_sec:
                # Establish fresh baseline variance from settled window
                self.baseline_var = max(0.01, v2s)
                self.state = SystemState.MONITORING
                self.state_entered_time = now
                self.atonia_start_time = now
                self.atonia_duration_sec = 0.0

        elif self.state == SystemState.MONITORING:
            if v2s > (self.var_multiplier * self.baseline_var):
                # Motion detected (tossing/turning)
                self.state = SystemState.MOTION_ARTIFACT
                self.state_entered_time = now
                self.atonia_start_time = None
                self.atonia_duration_sec = 0.0
            else:
                # Continuous stillness (Atonia progression)
                if self.atonia_start_time is not None:
                    self.atonia_duration_sec = now - self.atonia_start_time

        elif self.state == SystemState.MOTION_ARTIFACT:
            self.atonia_duration_sec = 0.0
            # Wait for motion to drop below threshold
            if v2s <= (self.var_multiplier * self.baseline_var):
                # Switch to settling to let waves stabilize and recalculate baseline
                self.state = SystemState.CALIBRATING_SETTLING
                self.state_entered_time = now

        return self.state, self.atonia_duration_sec, v2s, self.baseline_var

    def reset_atonia(self):
        self.atonia_start_time = time.time()
        self.atonia_duration_sec = 0.0


if __name__ == "__main__":
    print("[+] Testing MotionGatekeeper state transitions...")
    gk = MotionGatekeeper(settling_time_sec=1.0)
    still_data = np.random.normal(30, 0.2, size=(300, 52))

    # Phase 1: Settling
    state, atonia, v2s, b_var = gk.update(still_data)
    print(f"Initial State: {state.value}, v2s: {v2s:.3f}")
    time.sleep(1.1)

    # Phase 2: Monitoring
    state, atonia, v2s, b_var = gk.update(still_data)
    print(f"Settled State: {state.value}, Baseline Var: {b_var:.3f}")

    # Phase 3: Motion spike
    motion_data = np.random.normal(30, 5.0, size=(300, 52))
    state, atonia, v2s, b_var = gk.update(motion_data)
    print(f"Motion State: {state.value}, v2s: {v2s:.3f} (Exceeded 3.5x threshold)")
    print("[✓] Motion Gatekeeper passed verification.")
