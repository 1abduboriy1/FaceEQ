import cv2
import math
import time
import numpy as np
import mediapipe as mp
import pygame
from pathlib import Path
from dataclasses import dataclass

# ==========================================
# 1. State & Constants
# ==========================================
TRACK_FILE = "rock.mp3"
TARGET_SR = 44100
CHUNK_SEC = 0.12

@dataclass
class SessionState:
    active: bool = True
    playhead: float = 0.0
    duration: float = 0.0
    
    # Kinematics
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    
    # Audio Modifiers
    speed_mult: float = 1.0
    scrub_velocity: float = 0.0
    volume_level: float = 1.0
    
    face_visible: bool = False
    nose_pt: tuple = (0, 0)

# ==========================================
# 2. Audio Streamer (DSP & Playback)
# ==========================================
class AudioStreamer:
    def __init__(self, filepath: str):
        self._boot_mixer()
        self.waveform, self.sr = self._ingest_audio(filepath)
        self.duration = self.waveform.shape[0] / float(self.sr)
        self.channel = None
        self.next_chunk_time = 0.0

    def _boot_mixer(self):
        pygame.mixer.pre_init(TARGET_SR, size=-16, channels=2, buffer=512)
        pygame.init()
        try:
            pygame.mixer.init(frequency=TARGET_SR, size=-16, channels=2, buffer=512)
        except:
            pygame.mixer.init()

    def _ingest_audio(self, path: str):
        try:
            import librosa # type: ignore
            y, sr = librosa.load(path, sr=TARGET_SR, mono=False)
            audio = y[:, None] if y.ndim == 1 else y.T
            audio = audio.astype(np.float32)
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > 0: audio /= peak
            return audio, sr
        except Exception as e:
            raise RuntimeError(f"Audio load failed. Check librosa and {TRACK_FILE}. ({e})")

    def halt(self):
        if self.channel:
            try: self.channel.stop()
            except: pass
            self.channel = None

    def tick(self, state: SessionState, force: bool = False):
        if not state.active and not force:
            return

        self.halt()

        if state.playhead >= self.duration:
            state.playhead = self.duration
            state.active = False
            return

        # Slice the audio array based on speed multiplier
        src_duration = CHUNK_SEC * state.speed_mult
        start_idx = int(state.playhead * self.sr)
        end_idx = int(min(self.waveform.shape[0], (state.playhead + src_duration) * self.sr))
        
        chunk = self.waveform[start_idx:end_idx]
        out_frames = max(1, int(CHUNK_SEC * self.sr))
        
        # Resample for pitch/speed shifting
        processed = self._stretch_time(chunk, out_frames)
        processed_int16 = self._format_for_pygame(processed)

        # Play chunk and apply volume
        try:
            sound = pygame.sndarray.make_sound(processed_int16.copy(order="C"))
            sound.set_volume(state.volume_level)
            self.channel = sound.play()
        except Exception as e:
            print(f"DSP Error: {e}")

        state.playhead = max(0.0, min(self.duration, state.playhead + src_duration))
        self.next_chunk_time = time.monotonic() + CHUNK_SEC

    def _stretch_time(self, chunk, out_frames):
        if out_frames <= 0 or chunk.size == 0: 
            return np.zeros((max(0, out_frames), 2), dtype=np.float32)
        if chunk.shape[0] == 1: 
            return np.repeat(chunk, out_frames, axis=0)

        x_old = np.linspace(0.0, 1.0, num=chunk.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_frames, endpoint=False)
        out = np.empty((out_frames, chunk.shape[1]), dtype=np.float32)

        for c in range(chunk.shape[1]):
            out[:, c] = np.interp(x_new, x_old, chunk[:, c]).astype(np.float32)
        return out

    def _format_for_pygame(self, audio):
        if audio.shape[1] == 1: audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2: audio = audio[:, :2]
        return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16, copy=False)

# ==========================================
# 3. Head Tracker (Computer Vision)
# ==========================================
class HeadTracker:
    def __init__(self):
        self.vision = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.yaw, self.pitch, self.roll = 0.0, 0.0, 0.0

    def analyze(self, frame, state: SessionState):
        h, w = frame.shape[:2]
        results = self.vision.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if not results.multi_face_landmarks:
            state.face_visible = False
            return

        state.face_visible = True
        lm = results.multi_face_landmarks[0].landmark
        
        # Calculate Kinematics
        raw_yaw, raw_pitch, raw_roll = self._calc_angles(lm)
        
        # Exponential Moving Average Smoothing (Alpha = 0.2)
        self.yaw += 0.2 * (raw_yaw - self.yaw)
        self.pitch += 0.2 * (raw_pitch - self.pitch)
        self.roll += 0.2 * (raw_roll - self.roll)
        
        state.yaw, state.pitch, state.roll = self.yaw, self.pitch, self.roll
        state.nose_pt = (int(lm[1].x * w), int(lm[1].y * h))
        
        self._apply_control_curves(state)

    def _calc_angles(self, lm):
        # Yaw (Left/Right)
        eye_center_x = (lm[33].x + lm[263].x) / 2.0
        eye_width = abs(lm[263].x - lm[33].x)
        yaw = ((lm[1].x - eye_center_x) / eye_width) * 60.0 if eye_width > 0 else 0.0

        # Pitch (Up/Down)
        upper_face = lm[1].y - lm[10].y
        lower_face = lm[152].y - lm[1].y
        pitch = ((lower_face / upper_face) - 1.0) * 40.0 if upper_face > 0 else 0.0

        # Roll (Tilt Shoulder-to-Shoulder)
        dy = lm[263].y - lm[33].y
        dx = lm[263].x - lm[33].x
        roll = math.degrees(math.atan2(dy, dx))

        return np.clip(yaw, -35, 35), np.clip(pitch, -25, 25), np.clip(roll, -30, 30)

    def _apply_control_curves(self, state: SessionState):
        # Deadzones
        DZ_YAW, DZ_PITCH, DZ_ROLL = 6.0, 6.0, 5.0

        # Speed (Pitch)
        if abs(state.pitch) < DZ_PITCH: state.speed_mult = 1.0
        else:
            intensity = min(1.0, (abs(state.pitch) - DZ_PITCH) / 15.0)
            state.speed_mult = 1.0 + intensity if state.pitch > 0 else 1.0 - (intensity * 0.5)

        # Scrubbing (Yaw)
        if abs(state.yaw) < DZ_YAW: state.scrub_velocity = 0.0
        else:
            intensity = min(1.0, (abs(state.yaw) - DZ_YAW) / 20.0)
            state.scrub_velocity = intensity * 4.0 * (1 if state.yaw > 0 else -1)

        # Volume (Roll)
        if abs(state.roll) < DZ_ROLL: state.volume_level = 1.0
        else:
            intensity = min(1.0, (abs(state.roll) - DZ_ROLL) / 20.0)
            state.volume_level = 1.0 - intensity if state.roll > 0 else 1.0 # Right tilt lowers vol, Left tilt maxes it

# ==========================================
# 4. HUD Visuals (Edge Layout)
# ==========================================
class HUD:
    COLORS = {
        "bg": (30, 30, 30),
        "accent": (255, 50, 150), # Neon Pink/Purple vibe
        "text": (240, 240, 240),
        "alert": (50, 50, 255)
    }

    @classmethod
    def render(cls, frame, state: SessionState):
        h, w = frame.shape[:2]

        if state.face_visible:
            cv2.circle(frame, state.nose_pt, 5, cls.COLORS["accent"], -1)
            
            # --- Left Edge: Pitch/Speed Slider ---
            cv2.rectangle(frame, (20, int(h/4)), (30, int(h*3/4)), cls.COLORS["bg"], -1)
            speed_y = int(h/2 - (state.pitch / 25.0) * (h/4))
            cv2.circle(frame, (25, np.clip(speed_y, int(h/4), int(h*3/4))), 8, cls.COLORS["accent"], -1)
            cv2.putText(frame, "SPEED", (10, int(h/4)-10), cv2.FONT_HERSHEY_PLAIN, 1, cls.COLORS["text"], 1)

            # --- Right Edge: Roll/Volume Slider ---
            cv2.rectangle(frame, (w-30, int(h/4)), (w-20, int(h*3/4)), cls.COLORS["bg"], -1)
            vol_y = int(h*3/4 - (state.volume_level * (h/2)))
            cv2.circle(frame, (w-25, vol_y), 8, (50, 255, 255), -1)
            cv2.putText(frame, "VOL", (w-45, int(h/4)-10), cv2.FONT_HERSHEY_PLAIN, 1, cls.COLORS["text"], 1)

            # --- Bottom Center: Yaw/Scrub Slider ---
            cx, cy = int(w/2), h - 60
            cv2.rectangle(frame, (cx - 100, cy - 2), (cx + 100, cy + 2), cls.COLORS["bg"], -1)
            scrub_x = int(cx + (state.yaw / 35.0) * 100)
            cv2.circle(frame, (np.clip(scrub_x, cx-100, cx+100), cy), 8, cls.COLORS["accent"], -1)
            
        else:
            cv2.putText(frame, "AWAITING FACE DETECT...", (w//2 - 150, h//2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, cls.COLORS["alert"], 2)

        # Typography / Info Panel (Top Right now)
        status_txt = ">> PLAYING" if state.active else "|| PAUSED"
        cv2.putText(frame, status_txt, (w - 180, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cls.COLORS["accent"] if state.active else cls.COLORS["text"], 2)
        cv2.putText(frame, f"SPD: {state.speed_mult:.2f}x", (w - 180, 70), cv2.FONT_HERSHEY_PLAIN, 1.2, cls.COLORS["text"], 1)
        cv2.putText(frame, f"VOL: {int(state.volume_level*100)}%", (w - 180, 95), cv2.FONT_HERSHEY_PLAIN, 1.2, cls.COLORS["text"], 1)
        
        # Track Progress (Absolute Bottom)
        progress = state.playhead / state.duration if state.duration else 0
        cv2.rectangle(frame, (0, h-15), (w, h), cls.COLORS["bg"], -1)
        cv2.rectangle(frame, (0, h-15), (int(w * progress), h), cls.COLORS["accent"], -1)
        time_str = f"{state.playhead:.1f}s / {state.duration:.1f}s"
        cv2.putText(frame, time_str, (10, h-25), cv2.FONT_HERSHEY_PLAIN, 1, cls.COLORS["text"], 1)

# ==========================================
# 5. Core Application Loop
# ==========================================
class MotionPlayerApp:
    def __init__(self):
        if not Path(TRACK_FILE).exists():
            raise FileNotFoundError(f"Ensure {TRACK_FILE} is in this directory.")
            
        self.cam = cv2.VideoCapture(0)
        self.state = SessionState()
        self.audio = AudioStreamer(TRACK_FILE)
        self.state.duration = self.audio.duration
        self.tracker = HeadTracker()

    def execute(self):
        print("Starting MotionPlayer System...")
        self.audio.tick(self.state, force=True)
        prev_time = time.monotonic()

        while self.cam.isOpened():
            now = time.monotonic()
            dt = now - prev_time
            prev_time = now

            success, frame = self.cam.read()
            if not success: break
            frame = cv2.flip(frame, 1)

            # 1. Computer Vision Step
            self.tracker.analyze(frame, self.state)

            # 2. Audio Processing Step
            if self.state.active:
                self.state.playhead = np.clip(self.state.playhead + self.state.scrub_velocity * dt, 0.0, self.state.duration)
                
                # Check if it's time to buffer the next audio chunk
                if not self.audio.channel or not self.audio.channel.get_busy() or now >= self.audio.next_chunk_time - 0.01:
                    self.audio.tick(self.state)

            # 3. Graphics Step
            HUD.render(frame, self.state)
            cv2.imshow("MotionPlayer - Gesture Audio", frame)

            # 4. Inputs
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): break
            elif key == ord(" "):
                self.state.active = not self.state.active
                if self.state.active: self.audio.tick(self.state, force=True)
                else: self.audio.halt()

        self._shutdown()

    def _shutdown(self):
        self.cam.release()
        cv2.destroyAllWindows()
        self.tracker.vision.close()
        pygame.quit()

if __name__ == "__main__":
    app = MotionPlayerApp()
    app.execute()