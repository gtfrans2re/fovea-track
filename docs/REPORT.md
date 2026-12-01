# Fovea-Track: Technical Report & Design Decisions

## 1. Architecture & Data Flow

`Fovea-Track` decouples asynchronous camera perception from a deterministic **30 Hz** (`33.33 ms`) tracking, attention-policy, and head-control loop on Ubuntu 24.04 LTS.

```mermaid
flowchart LR
    CAM["V4L2 Webcam\n(/dev/video*)"] --> PERC["PerceptionWorker (Async Thread)\nMediaPipe BlazeFace + ROI Frame-Diff"]
    PERC -- "Latest Snapshot\n(Lock-Protected Buffer)" --> LOOP

    subgraph LOOP["Deterministic 30 Hz Control & HUD Loop (33.3 ms)"]
        TRK["2D Kalman Tracker + Hungarian IDs\n(1.85 s Occlusion Coasting)"] --> POL["Attention Policy & 4-State FSM\n(idle / engaging / engaged / disengaging)"]
        POL --> GEO["Pinhole Camera Geometry\n(Eye-Bridge (u,v) -> Desired Yaw/Pitch)"]
        GEO --> CTL["Velocity & Accel Clamped Controller\n(95 deg/s, 340 deg/s^2)"]
        CTL --> CMD["30 Hz HeadCommand JSONL\n+ Pygame Live Debug HUD"]
    end
```

## 2. Camera Angle Model & Target-Point Definition

* **Aim Point $(u, v)$:** Eye-bridge midpoint computed from MediaPipe BlazeFace left and right eye keypoints (`0.5 * (kp[0] + kp[1])`), falling back to `(x1 + 0.5*w, y1 + 0.38*h)` if keypoints are unavailable. Eye-level aiming avoids vertical drift from open mouths or chin movement.
* **Pinhole Projection:** Assuming principal point at image center $(c_x, c_y) = (W/2, H/2) = (320, 240)$, square pixels ($f_x = f_y$), and horizontal field of view $\text{HFOV} = 65^\circ$ (`CAMERA_HFOV_DEG`):
  $$f_x = f_y = \frac{W}{2 \tan(\text{HFOV}/2)} = 502.3\text{ px}, \quad \text{yaw} = \text{atan2}(u - c_x, f_x), \quad \text{pitch} = \text{atan2}(v - c_y, f_y)$$
  Positive yaw turns right; positive pitch tilts downward.

## 3. Target-Selection & Switching Policy

Each active track receives a bounded salience score $S \in [0, 1]$:
$$S = 0.35 \cdot A_{\text{norm}} + 0.25 \cdot C_{\text{center}} + 0.40 \cdot M_{\text{wave}}$$
where $A_{\text{norm}}$ is normalized face area, $C_{\text{center}}$ is proximity to the optical center, and $M_{\text{wave}}$ is an EMA-smoothed frame-difference motion cue computed over an expanded upper-torso/face ROI (`±1.2×` face width, `+1.4×` height) to capture hand waves.

* **States:**
  * `idle`: No track meets `min_acquire_salience = 0.16`; head smoothly returns to `(0°, 0°)`.
  * `engaging`: Target selected (`target_id` assigned); slewing toward target until `dwell >= 0.45 s` with `angle_error <= 12°` (or `0.90 s` max).
  * `engaged`: Holding and tracking the selected target.
  * `disengaging`: Active target missed/occluded; coasting via Kalman prediction for up to `occlusion_timeout_s = 1.80 s` before releasing to `idle`. Reappearance within `1.80 s` transitions directly back to `engaged` with the **same `target_id`**.
* **Anti-Flicker Switching:** After a `min_hold_s = 1.20 s` commitment window, a challenger track replaces the active target only if $S_{\text{challenger}} - S_{\text{active}} \ge 0.22$ continuously for `challenger_dwell_s = 0.85 s`.

## 4. Tracking, Smoothing, Prediction & Limitations

* **Tracking & Prediction:** A 6-state 2D Kalman filter (`[u, v, du, dv, w, h]`) with Hungarian optimal assignment (`max_match_dist = 150 px`) steps at `30 Hz` regardless of camera rate (`~15–27 FPS`). Velocity damping (`0.96` per tick) prevents runaway extrapolation during occlusion.
* **Head Control Smoothing:** Trapezoidal braking velocity profile (`max_vel = 95 °/s`, `max_accel = 340 °/s²`, `deadband = 0.35°`) eliminates frame-to-frame micro-jitter while tracking fast lateral crossings smoothly.
* **Known Limitations & Intentionally Cut Work:**
  1. Uncalibrated $\text{HFOV} = 65^\circ$ and zero radial lens distortion introduce up to `~2–4°` peripheral error on wide-angle lenses.
  2. Single-hypothesis appearance-free Kalman association can swap IDs if two people cross paths while simultaneously occluded.
  3. Intentionally omitted (within the 6–8 h timebox): full checkerboard camera calibration, deep ReID embeddings, and audio-DOA microphone beamforming.

---

## 5. Answers to Written Questions

1. **Why separate perception, tracking/policy, and command loops? What happens when perception stalls?**
   Camera capture and neural face detection have variable latency (`35–70 ms`, `~15.1 FPS` under load), whereas actuator control requires deterministic `30 Hz` (`33.3 ms`) timing to keep velocity/acceleration integration accurate. Separating perception into an asynchronous worker publishing to a lock-protected snapshot buffer guarantees the `30 Hz` loop never blocks. If perception stalls (verifiable live via `[P] Stall 1.5s`), the `30 Hz` loop continues uninterrupted: the Kalman filter coasts the target's trajectory, the FSM shifts to `disengaging`, and if perception recovers within `1.80 s`, tracking resumes seamlessly without dropping `target_id`.
2. **How does target-selection prevent rapid switching? Under what exact conditions does it switch or let go?**
   Three mechanisms prevent oscillation: (a) a `1.20 s` minimum hold timer after acquisition, (b) a salience hysteresis margin requiring a challenger to exceed the current target by $\Delta S \ge 0.22$, and (c) a `0.85 s` continuous dwell timer that resets if the challenger drops below margin for even one tick. It switches **only** when `held_for >= 1.20 s` AND a visible challenger sustains `S_other - S_active >= 0.22` for `0.85 s` (e.g., waving distinctly). It lets go (`disengaging` $\to$ `idle`) **only** when the active target remains undetected for `1.80 s`.
3. **How are image targets converted to yaw and pitch, and where will it be inaccurate?**
   We project the eye-bridge midpoint $(u, v)$ through a pinhole model with centered principal point $(W/2, H/2)$ and focal length $f = (W/2)/\tan(\text{HFOV}/2)$ via $\text{yaw} = \text{atan2}(u - c_x, f)$ and $\text{pitch} = \text{atan2}(v - c_y, f)$. It assumes zero radial distortion, a centered optical axis, square pixels, and $\text{HFOV} = 65^\circ$. It will be inaccurate near image corners on wide-angle webcams (barrel distortion), on cameras with a different true FOV, or at very close range (`< 0.4 m`) where parallax between the camera lens and physical head pivot matters.
4. **How do tracking, smoothing, prediction, and attention states interact during fast motion or missed detections? What stability/responsiveness tradeoff was made?**
   During fast motion, the Kalman filter estimates pixel velocity `(du, dv)` and predicts forward at `30 Hz` between camera frames while the head controller slews up to `95 °/s`. During a missed detection, the FSM enters `disengaging` rather than snapping to `idle`, letting Kalman prediction coast the aim point for `1.80 s`. We prioritized **stability over raw snap responsiveness** (`0.45 s` engagement confirmation, `0.35°` deadband, `340 °/s²` acceleration cap): the commanded reticle visibly lags desired angle by `~0.1–0.2 s` during rapid sweeps, but completely eliminates robotic jitter and false target switches.
5. **What more could you have done with more time?**
   With additional time, I would add: (a) lightweight color-histogram / MobileNet appearance descriptors in the Hungarian cost matrix to preserve identities across multi-person crossings, (b) head-pose yaw/pitch gaze estimation so the character prioritizes people looking *at* the camera over passersby, and (c) stereo or dual-mic audio direction-of-arrival (DOA) to cue attention toward off-camera speakers before they enter the field of view.