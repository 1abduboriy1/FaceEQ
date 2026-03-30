# MotionPlayer 🎧🤖 (Formerly FaceEQ)

A hands-free, gesture-controlled media player powered by computer vision. MotionPlayer maps real-time 3D head kinematics (Yaw, Pitch, and Roll) to audio digital signal processing (DSP) parameters, allowing you to completely control a song without touching a keyboard or mouse.

This project serves as an exploration of continuous sensor data smoothing, multi-axis 3D coordinate mapping, and object-oriented Python architecture.

## ✨ Features: The 3D Control Trinity

Unlike standard 2D trackers, MotionPlayer utilizes all three axes of human head rotation:

* **⏪ Scrubbing (Yaw):** Turn your head left or right to rewind or fast-forward through the track.
* **⏩ Speed/Pitch (Pitch):** Nod your head up or down to dynamically increase or decrease the playback speed multiplier.
* **🔊 Volume (Roll):** Tilt your head ear-to-shoulder to adjust the master volume. 
* **🎛️ Edge-Mapped HUD:** A custom, futuristic UI that anchors active sliders to the edges of the screen (Speed on the left, Volume on the right, Scrub on the bottom) for a clean, non-obtrusive viewing experience.
* **🛡️ Deadzone Logic:** Software-defined neutral zones prevent accidental triggers when you are just resting or looking straight ahead.

## 🏗️ Architecture

The codebase is structured using a strict Object-Oriented modular design to separate concerns:
* `MotionPlayerApp`: The main controller and application loop.
* `HeadTracker`: Handles webcam ingestion and MediaPipe 3D landmark math (calculating radians/degrees for all 3 axes).
* `AudioStreamer`: A custom DSP engine that buffers, resamples, and time-stretches audio arrays on the fly using pure NumPy before handing them to Pygame.
* `SessionState`: A centralized dataclass tracking the live state of the application.
* `HUD`: A static visual renderer for the OpenCV UI overlay.

## 🛠️ Tech Stack
* **OpenCV (`cv2`)**: Webcam capture and UI rendering.
* **MediaPipe**: 468-point 3D facial landmark detection.
* **NumPy**: Matrix math for coordinate geometry and audio array time-stretching.
* **Pygame**: Low-latency audio buffer playback.
* **Librosa**: High-fidelity audio ingestion and sample rate conversion.

## 🚀 Installation & Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/MotionPlayer.git](https://github.com/yourusername/MotionPlayer.git)
   cd MotionPlayer