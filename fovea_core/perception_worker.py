import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from fovea_core.schemas import Detection, PerceptionSnapshot

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
BLAZEFACE_PATH = MODEL_DIR / "blaze_face_short_range.tflite"
BLAZEFACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


class PerceptionWorker:
    """
    Asynchronous perception thread:
      1. Captures V4L2 camera frames at native camera rate.
      2. Detects faces + eye keypoints via MediaPipe BlazeFace (with Haar fallback).
      3. Computes a dynamic wave/motion salience cue in an expanded upper-body/face ROI.
      4. Publishes timestamped PerceptionSnapshots into a lock-protected buffer.
    """

    def __init__(self) -> None:
        self.cap = self._open_camera()
        self.detector = None
        self.haar = None
        self._init_detector()

        self._lock = threading.Lock()
        self._latest_snapshot: Optional[PerceptionSnapshot] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None

        self._seq_id = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _open_camera() -> cv2.VideoCapture:
        env_idx = os.getenv("CAMERA_INDEX")
        if env_idx is not None:
            candidates = [int(env_idx)]
        else:
            devs = sorted(
                Path("/dev").glob("video*"),
                key=lambda p: int(p.name.replace("video", ""))
                if p.name.replace("video", "").isdigit()
                else -1,
                reverse=True,
            )
            candidates = [
                int(p.name.replace("video", ""))
                for p in devs
                if p.name.replace("video", "").isdigit()
            ]

        for idx in candidates:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, _ = cap.read()
                if ok:
                    print(f"[PerceptionWorker] Opened V4L2 camera at /dev/video{idx}")
                    return cap
            cap.release()

        raise RuntimeError(
            "No readable V4L2 camera found. Set CAMERA_INDEX=<N> or check /dev/video*."
        )

    def _init_detector(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            if not BLAZEFACE_PATH.exists():
                print("[PerceptionWorker] Downloading MediaPipe blaze_face_short_range.tflite...")
                urllib.request.urlretrieve(BLAZEFACE_URL, BLAZEFACE_PATH)

            base_opts = mp_python.BaseOptions(model_asset_path=str(BLAZEFACE_PATH))
            opts = vision.FaceDetectorOptions(
                base_options=base_opts,
                min_detection_confidence=0.5,
            )
            self.detector = vision.FaceDetector.create_from_options(opts)
            self._mp = mp
            print("[PerceptionWorker] MediaPipe BlazeFace FaceDetector ready.")
        except Exception as exc:
            print(f"[PerceptionWorker] MediaPipe unavailable ({exc}); using OpenCV Haar fallback.")
            cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade)

    def _compute_motion_salience(
        self, gray: np.ndarray, bbox: Tuple[float, float, float, float]
    ) -> float:
        """
        Measures dynamic wave/pose activity in an expanded ROI around and beside the face.
        Returns a normalized cue in [0.0, 1.0].
        """
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            return 0.0

        h, w = gray.shape
        x1, y1, x2, y2 = bbox
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)

        # Expand horizontally by 1.2x face width and downward by 1.4x to capture hand waves
        rx1 = max(0, int(x1 - 1.2 * bw))
        rx2 = min(w, int(x2 + 1.2 * bw))
        ry1 = max(0, int(y1 - 0.3 * bh))
        ry2 = min(h, int(y2 + 1.4 * bh))

        if rx2 <= rx1 or ry2 <= ry1:
            return 0.0

        diff = cv2.absdiff(gray[ry1:ry2, rx1:rx2], self._prev_gray[ry1:ry2, rx1:rx2])
        # Threshold minor sensor noise (< 12 intensity units)
        active_px = float(np.mean(diff > 12))
        # ~22% active pixels in the ROI corresponds to strong waving/motion
        return float(np.clip(active_px / 0.22, 0.0, 1.0))

    def _detect_frame(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        detections: List[Detection] = []

        if self.detector is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self.detector.detect(mp_img)

            for det in res.detections:
                bb = det.bounding_box
                x1 = float(max(0, bb.origin_x))
                y1 = float(max(0, bb.origin_y))
                x2 = float(min(w, bb.origin_x + bb.width))
                y2 = float(min(h, bb.origin_y + bb.height))
                conf = float(det.categories[0].score) if det.categories else 0.75

                # Aim point: eye-bridge midpoint from BlazeFace keypoints (0=right_eye, 1=left_eye)
                if det.keypoints and len(det.keypoints) >= 2:
                    u = float((det.keypoints[0].x + det.keypoints[1].x) * 0.5 * w)
                    v = float((det.keypoints[0].y + det.keypoints[1].y) * 0.5 * h)
                else:
                    u = (x1 + x2) * 0.5
                    v = y1 + 0.38 * (y2 - y1)

                motion = self._compute_motion_salience(gray, (x1, y1, x2, y2))
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        aim_point=(u, v),
                        confidence=conf,
                        motion_salience=motion,
                    )
                )
        else:
            faces = self.haar.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50)
            )
            for (x, y, fw, fh) in faces:
                x1, y1, x2, y2 = float(x), float(y), float(x + fw), float(y + fh)
                u = x1 + 0.5 * fw
                v = y1 + 0.38 * fh
                motion = self._compute_motion_salience(gray, (x1, y1, x2, y2))
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        aim_point=(u, v),
                        confidence=0.80,
                        motion_salience=motion,
                    )
                )

        self._prev_gray = gray
        return detections

    def _loop(self) -> None:
        prev_ts = time.time()
        fps_ema = 20.0

        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue

            detections = self._detect_frame(frame)
            now = time.time()
            dt = max(now - prev_ts, 1e-4)
            prev_ts = now
            fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)

            self._seq_id += 1
            h, w = frame.shape[:2]
            snap = PerceptionSnapshot(
                seq_id=self._seq_id,
                timestamp=now,
                frame_width=w,
                frame_height=h,
                perception_fps=round(fps_ema, 1),
                detections=detections,
            )
            with self._lock:
                self._latest_snapshot = snap
                self._latest_frame = frame

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def get_latest(self) -> Tuple[Optional[PerceptionSnapshot], Optional[np.ndarray]]:
        with self._lock:
            frame_copy = None if self._latest_frame is None else self._latest_frame.copy()
            return self._latest_snapshot, frame_copy

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()