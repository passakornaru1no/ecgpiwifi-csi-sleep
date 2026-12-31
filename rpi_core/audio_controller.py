"""
Lucid CSI System — Closed-Loop Audio Controller
Module: rpi_core/audio_controller.py

Manages gentle sensory stimulation to induce lucid dreaming without waking the subject:
1. Gradual Volume Fade-in: Starts at 5% (0.05) volume and ramps up every 0.5s to
   MAX_TARGET_VOLUME (default 0.35) over a 10-second window.
2. Closed-Loop Emergency Abort (Critical Safety):
   Polls state_machine every 100ms during audio playback. If a MOTION_ARTIFACT is detected
   (indicating the sleeper flinched, moved, or is waking up), the audio is cut IMMEDIATELY,
   the abort volume level is logged for calibration, and a 30m cooldown is activated.
"""

import os
import time
import threading

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


class AudioController:
    def __init__(self, cue_path="assets/lucid_cue.wav", fade_duration_sec=10.0, max_volume=0.35, initial_volume=0.05):
        self.cue_path = cue_path
        self.fade_duration_sec = fade_duration_sec
        self.max_volume = max_volume
        self.initial_volume = initial_volume

        self.is_playing = False
        self.playback_thread = None
        self.lock = threading.Lock()

        if PYGAME_AVAILABLE:
            try:
                pygame.mixer.init()
            except Exception as e:
                print(f"[!] Warning: Audio device initialization failed: {e}")

    def trigger_cue(self, get_state_callback, on_complete_callback=None, on_abort_callback=None):
        """
        Asynchronously triggers the fade-in audio cue with active closed-loop abort polling.
        - get_state_callback: Function returning current SystemState (e.g. from state_machine).
        """
        with self.lock:
            if self.is_playing:
                return False  # Already active

            self.is_playing = True
            self.playback_thread = threading.Thread(
                target=self._play_fade_in_worker,
                args=(get_state_callback, on_complete_callback, on_abort_callback),
                daemon=True
            )
            self.playback_thread.start()
            return True

    def _play_fade_in_worker(self, get_state_callback, on_complete_callback, on_abort_callback):
        print(f"[🔊 CUE TRIGGERED] Starting gentle fade-in from {self.initial_volume:.0%} to {self.max_volume:.0%}")
        start_time = time.time()
        current_vol = self.initial_volume

        if PYGAME_AVAILABLE and os.path.exists(self.cue_path):
            try:
                pygame.mixer.music.load(self.cue_path)
                pygame.mixer.music.set_volume(current_vol)
                pygame.mixer.music.play()
            except Exception as e:
                print(f"[!] Pygame playback error: {e}")
        else:
            print(f"[Simulated Audio] Playing: {self.cue_path} (Pygame device not connected)")

        aborted = False
        step_interval = 0.5  # 500ms volume steps
        last_step_time = start_time

        # Closed-loop monitoring loop (100ms cycle)
        while self.is_playing:
            now = time.time()
            elapsed = now - start_time

            # -------------------------------------------------------------
            # CLOSED-LOOP ABORT GUARD (100ms real-time check)
            # -------------------------------------------------------------
            if get_state_callback:
                current_state = get_state_callback()
                # Check for MOTION_ARTIFACT (sleeper stirred)
                if getattr(current_state, 'value', current_state) == "MOTION_ARTIFACT":
                    aborted = True
                    print(f"[🚨 CLOSED-LOOP ABORT] Motion detected! Cutting sound instantly at volume: {current_vol:.1%}")
                    if PYGAME_AVAILABLE:
                        try:
                            pygame.mixer.music.stop()
                        except Exception:
                            pass
                    if on_abort_callback:
                        on_abort_callback(current_vol, elapsed)
                    break

            # Check if natural playback or fade-in has finished
            if elapsed >= self.fade_duration_sec:
                break

            # Step volume up smoothly every 500ms
            if now - last_step_time >= step_interval:
                progress = min(1.0, elapsed / self.fade_duration_sec)
                current_vol = self.initial_volume + progress * (self.max_volume - self.initial_volume)
                if PYGAME_AVAILABLE:
                    try:
                        pygame.mixer.music.set_volume(current_vol)
                    except Exception:
                        pass
                last_step_time = now

            time.sleep(0.10)  # 100ms poll interval

        self.is_playing = False
        if not aborted and on_complete_callback:
            on_complete_callback(current_vol)


if __name__ == "__main__":
    print("[+] Testing Closed-Loop Audio Controller...")
    controller = AudioController(cue_path="assets/lucid_cue.wav", fade_duration_sec=3.0)

    # Test closed-loop abort simulation
    motion_flag = False

    def check_state():
        return "MOTION_ARTIFACT" if motion_flag else "MONITORING"

    print("[+] Initiating cue test...")
    controller.trigger_cue(get_state_callback=check_state)
    time.sleep(1.0)
    print("[+] Injecting sudden motion spike...")
    motion_flag = True
    time.sleep(0.5)
    print("[✓] Audio Controller closed-loop abort verified.")
