# Fovea-Track: Real-Time Active-Vision Attention & 30 Hz Head Control

A real-time active-vision perception, multi-target tracking, and attention-policy engine running live on a laptop webcam. Decouples asynchronous face/motion perception from a deterministic **30 Hz** head-command stream (`yaw_deg`, `pitch_deg`, `target_id`, `attention_state`) with smooth, speed-limited kinematics and an interactive debug HUD.

![Fovea-Track live 30 Hz attention and head-control HUD](assets/fovea_hud_demo.png)

## Table of Contents
- [Architecture & Data Flow](#architecture--data-flow)
- [Camera Angle Geometry](#camera-angle-geometry)
- [Attention Policy & State Machine](#attention-policy--state-machine)
- [Live Measured Performance](#live-measured-performance)
- [Development Milestones](#development-milestones)
- [Setup & Run (Ubuntu 24.04 LTS)](#setup--run-ubuntu-2404-lts)
- [Demo Recording Checklist](#demo-recording-checklist)
- [Troubleshooting & Environment Notes](#troubleshooting--environment-notes)
- [AI-Assisted Development](#ai-assisted-development)
- [References](#references)

## Architecture & Data Flow
```mermaid
flowchart LR
    CAM["USB / Laptop Camera\n(/dev/video*)"] --> PERC["Async Perception Thread\nMediaPipe BlazeFace + Frame-Diff Motion Salience"]
    PERC -- "Latest Snapshot\n(Lock-Protected Buffer)" --> LOOP

    subgraph LOOP["Deterministic 30 Hz Control & HUD Loop (33.3 ms)"]
        TRK["2D Kalman Tracker + Hungarian IDs\n(1.85 s Occlusion Coasting)"] --> POL["Attention Policy & 4-State FSM\n(idle / engaging / engaged / disengaging)"]
        POL --> GEO["Pinhole Angle Model\n(Eye-Bridge (u,v) -> Desired Yaw/Pitch)"]
        GEO --> CTL["Velocity & Accel Clamped Controller\n(95 deg/s, 340 deg/s^2)"]
        CTL --> CMD["30 Hz HeadCommand Stream\n+ Pygame Live Debug HUD"]
    end
```

See [`docs/REPORT.md`](docs/REPORT.md) for the complete 2-page technical report, design tradeoffs, and answers to the five written questions.

## Camera Angle Geometry
- **Aim Target Point:** Eye-bridge midpoint $(u, v)$ computed from BlazeFace left/right eye keypoints (falling back to upper-third face box center if keypoints are absent).
- **Pinhole Intrinsics:** Approximated from frame dimensions $(W, H) = (640, 480)$ assuming principal point at image center $(c_x, c_y) = (320, 240)$, square pixels ($f_x = f_y = 502.3\text{ px}$), and horizontal field of view $\text{HFOV} = 65^\circ$ (configurable via `CAMERA_HFOV_DEG`):
  $$f_x = f_y = \frac{W}{2 \tan(\text{HFOV}/2)}, \quad \text{yaw} = \text{atan2}(u - c_x, f_x), \quad \text{pitch} = \text{atan2}(v - c_y, f_y)$$
- **Sign Convention:** Positive yaw to the right; positive pitch downward.

## Attention Policy & State Machine
- **States:** `idle` (no active target) $\to$ `engaging` (target acquired, slewing / confirming stability over `0.45 s`) $\to$ `engaged` (holding and tracking target) $\to$ `disengaging` (target occluded/lost, coasting via Kalman prediction for up to `1.80 s` before releasing to `idle`).
- **Salience & Anti-Flicker Switching:** Each track is scored by normalized face area (`0.35`), image centrality (`0.25`), and a **dynamic wave/motion cue** (`0.40`, mean absolute frame difference in the upper-torso/face ROI). A challenger track replaces the active target only after a `1.20 s` minimum hold window and only if its salience exceeds the active target by $\Delta S > 0.22$ continuously for `0.85 s`.

## Live Measured Performance
- **Command Stream Rate:** **29.9 – 30.0 Hz** steady (`33.3 ms` tick interval, non-blocking).
- **Perception Throughput:** **15.1 – 27.0 FPS** on CPU (MediaPipe BlazeFace XNNPACK delegate on `/dev/video48`).
- **Tracking & Aiming:** Smooth convergence between desired and commanded angles (e.g., `Cmd Yaw +1.32°` tracking `Des Yaw +1.43°`, `Cmd Pitch +9.81°` tracking `Des Pitch +9.86°` in `ENGAGED` state).

## Development Milestones
- [x] **Milestone 1:** Repository scaffolding, typed 30 Hz command schemas (`fovea_core/schemas.py`), and pinhole aim-geometry model (`fovea_core/camera_geometry.py`).
- [x] **Milestone 2:** Asynchronous BlazeFace + dynamic motion perception worker (`fovea_core/perception_worker.py`) and 2D Kalman multi-target tracker (`fovea_core/tracker.py`).
- [x] **Milestone 3:** Salience-based attention policy FSM (`fovea_core/attention_policy.py`) and velocity/acceleration-limited 30 Hz head controller (`fovea_core/head_controller.py`).
- [x] **Milestone 4:** Live Pygame debug HUD, 30 Hz main loop, and one-command launcher (`fovea_core/debug_hud.py`, `fovea_core/main.py`, `run.sh`).
- [x] **Milestone 5:** Live demo validation and final 2-page technical report + written answers (`docs/REPORT.md`).

## Setup & Run (Ubuntu 24.04 LTS)
```bash
source ~/PAIR/pair_venv/bin/activate
cd ~/PAIR/fovea-track
pip install -r requirements.txt
chmod +x run.sh
./run.sh
```
*(Interactive HUD hotkeys: `[P]` simulate `1.5 s` perception stall, `[R]` reset tracker/state, `[Q]` quit cleanly.)*

## Demo Recording Checklist
1. **Presence:** One person enters, remains, and leaves (`idle` $\to$ `engaging` $\to$ `engaged` $\to$ `disengaging` $\to$ `idle`).
2. **Selection:** Two people visible; one waves/moves distinctly and takes over attention after the `0.85 s` dwell threshold.
3. **Speed:** One person crosses the frame quickly (shows Kalman velocity prediction + speed-limited commanded lag catching up smoothly).
4. **Continuity:** Selected person is occluded for `1–2 s` and reappears with the **same `target_id`**.
5. **Difficult Light:** Low light or strong backlight test showing detection/tracking behavior and graceful release.

## Troubleshooting & Environment Notes
- **Clean Exit on Quit (`Q` / `Esc`) with V4L2 & MediaPipe Threads:** Calling `cap.release()` while a background thread is blocked in V4L2 `cap.read()`—or waiting on MediaPipe's C++ XNNPACK thread pool at interpreter exit—can hang on Ubuntu. `fovea_core/main.py` flushes `logs/session_summary.json` first, closes Pygame, and exits via `os._exit(0)`.
- **V4L2 Metadata Node Warning (`VIDEOIO(V4L2:/dev/video49): can't open camera by index`):** USB webcams expose two V4L2 nodes (capture stream at `/dev/video48` and metadata node at `/dev/video49`). `PerceptionWorker` probes `/dev/video*` in reverse order, skips metadata nodes automatically, and locks onto the capture stream (`/dev/video48`).
- **MediaPipe EGL ES3 Fallback Warnings:** On CPU-only Linux laptops, MediaPipe logs `Creating a context with OpenGL ES 3 failed... Fall back on OpenGL ES 2` before initializing the TensorFlow Lite XNNPACK CPU delegate. This is expected and non-fatal.

## AI-Assisted Development
This project was developed with AI-assisted coding and architectural review. All tracking parameters, attention policy thresholds, pinhole geometry assumptions, live tests, and written explanations were verified and authored by the candidate.

## References
- **MediaPipe BlazeFace (`FaceDetector`):** Google AI Edge MediaPipe Tasks Vision API. https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector
- **Kalman Filtering & Linear Assignment:** Welch, G., & Bishop, G. (1995). *An Introduction to the Kalman Filter*; Kuhn, H. W. (1955). *The Hungarian Method for the Assignment Problem.*
- **Pinhole Camera Model:** Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision.* Cambridge University Press.
- **Pygame & OpenCV:** Real-time HUD rendering and V4L2 camera capture. https://www.pygame.org/ | https://opencv.org/