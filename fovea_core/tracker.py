import math
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from fovea_core.schemas import Detection, TrackState


class KalmanTrack:
    """2D Constant-Velocity Kalman Filter tracking [u, v, du, dv, w, h]."""

    def __init__(self, track_id: int, det: Detection, now: float) -> None:
        self.track_id = track_id
        u, v = det.aim_point
        x1, y1, x2, y2 = det.bbox
        w = max(x2 - x1, 10.0)
        h = max(y2 - y1, 10.0)

        self.x = np.array([u, v, 0.0, 0.0, w, h], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 400.0, 400.0, 50.0, 50.0])

        self.created_at = now
        self.last_seen_at = now
        self.hits = 1
        self.motion_ema = det.motion_salience
        self.confidence = det.confidence

    def predict(self, dt: float) -> None:
        F = np.eye(6, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        # Gentle velocity damping so coasting tracks decelerate smoothly during occlusion
        F[2, 2] = 0.96
        F[3, 3] = 0.96

        Q = np.diag([4.0, 4.0, 120.0 * dt, 120.0 * dt, 4.0, 4.0])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.x[4] = max(self.x[4], 12.0)
        self.x[5] = max(self.x[5], 12.0)

    def update(self, det: Detection, now: float) -> None:
        u, v = det.aim_point
        x1, y1, x2, y2 = det.bbox
        w = max(x2 - x1, 10.0)
        h = max(y2 - y1, 10.0)
        z = np.array([u, v, w, h], dtype=np.float64)

        H = np.zeros((4, 6), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 4] = 1.0
        H[3, 5] = 1.0

        R = np.diag([16.0, 16.0, 36.0, 36.0])
        y = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        self.P = (np.eye(6) - K @ H) @ self.P

        self.last_seen_at = now
        self.hits += 1
        self.motion_ema = 0.65 * self.motion_ema + 0.35 * det.motion_salience
        self.confidence = det.confidence

    def bbox(self) -> Tuple[float, float, float, float]:
        u, v, _, _, w, h = self.x
        # Eye-bridge is ~38% down from top of bounding box
        x1 = u - 0.5 * w
        y1 = v - 0.38 * h
        return (float(x1), float(y1), float(x1 + w), float(y1 + h))


class MultiTargetTracker:
    """30 Hz Kalman + Hungarian multi-target tracker with occlusion coasting."""

    def __init__(self, max_coast_s: float = 1.85, max_match_dist_px: float = 150.0) -> None:
        self.max_coast_s = max_coast_s
        self.max_match_dist_px = max_match_dist_px
        self.tracks: Dict[int, KalmanTrack] = {}
        self._next_id = 1
        self._last_seq_id = -1

    def step(
        self,
        dt: float,
        now: float,
        detections: List[Detection],
        seq_id: int,
        frame_w: int,
        frame_h: int,
    ) -> List[TrackState]:
        # 1. Predict all existing tracks forward at 30 Hz
        for trk in self.tracks.values():
            trk.predict(dt)

        # 2. Associate detections only when a new perception snapshot arrives
        if seq_id != self._last_seq_id:
            self._last_seq_id = seq_id
            self._associate_and_update(detections, now)

        # 3. Prune tracks whose occlusion coasting window expired
        expired = [
            tid
            for tid, trk in self.tracks.items()
            if (now - trk.last_seen_at) > self.max_coast_s
        ]
        for tid in expired:
            del self.tracks[tid]

        # 4. Build TrackState list with composite salience scores
        states: List[TrackState] = []
        cx, cy = frame_w * 0.5, frame_h * 0.5
        ref_area = max(frame_w * frame_h * 0.12, 1.0)

        for tid, trk in self.tracks.items():
            time_since_seen = max(0.0, now - trk.last_seen_at)
            is_coasting = time_since_seen > 0.12

            u, v, du, dv, w, h = trk.x
            area_norm = float(np.clip((w * h) / ref_area, 0.0, 1.0))
            center_dist = math.hypot((u - cx) / max(cx, 1.0), (v - cy) / max(cy, 1.0))
            centrality = float(np.clip(1.0 - 0.5 * center_dist, 0.0, 1.0))

            # Composite salience: face prominence + centrality + dynamic wave/motion cue
            salience = 0.35 * area_norm + 0.25 * centrality + 0.40 * trk.motion_ema
            if is_coasting:
                salience *= max(0.0, 1.0 - (time_since_seen / self.max_coast_s))

            states.append(
                TrackState(
                    track_id=tid,
                    bbox=trk.bbox(),
                    aim_point=(float(u), float(v)),
                    velocity_px=(float(du), float(dv)),
                    salience=round(float(salience), 4),
                    motion_salience=round(float(trk.motion_ema), 4),
                    age_s=round(now - trk.created_at, 2),
                    time_since_seen_s=round(time_since_seen, 2),
                    is_coasting=is_coasting,
                )
            )

        return states

    def _associate_and_update(self, detections: List[Detection], now: float) -> None:
        track_ids = list(self.tracks.keys())
        matched_tracks = set()
        matched_dets = set()

        if track_ids and detections:
            cost = np.full((len(track_ids), len(detections)), 1e6, dtype=np.float64)
            for r, tid in enumerate(track_ids):
                tu, tv = self.tracks[tid].x[0], self.tracks[tid].x[1]
                for c, det in enumerate(detections):
                    du, dv = det.aim_point
                    dist = math.hypot(tu - du, tv - dv)
                    if dist <= self.max_match_dist_px:
                        cost[r, c] = dist

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1e5:
                    tid = track_ids[r]
                    self.tracks[tid].update(detections[c], now)
                    matched_tracks.add(tid)
                    matched_dets.add(c)

        # Decay motion salience slightly on unmatched tracks
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid].motion_ema *= 0.90

        # Spawn new tracks for unmatched detections
        for c, det in enumerate(detections):
            if c not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = KalmanTrack(tid, det, now)