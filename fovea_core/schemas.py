import time
from typing import List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

AttentionState = Literal["idle", "engaging", "engaged", "disengaging"]


class Detection(BaseModel):
    """Single frame detection from the asynchronous perception worker."""
    bbox: Tuple[float, float, float, float]       # (x1, y1, x2, y2) in pixels
    aim_point: Tuple[float, float]                # (u, v) eye-bridge midpoint in pixels
    confidence: float
    motion_salience: float = 0.0                  # Dynamic wave/motion cue in [0.0, 1.0]


class PerceptionSnapshot(BaseModel):
    """Thread-safe packet published by the perception worker at its native rate."""
    seq_id: int
    timestamp: float
    frame_width: int
    frame_height: int
    perception_fps: float
    detections: List[Detection] = Field(default_factory=list)


class TrackState(BaseModel):
    """Filtered state of a tracked person/face maintained at 30 Hz."""
    track_id: int
    bbox: Tuple[float, float, float, float]
    aim_point: Tuple[float, float]                # Filtered (u, v)
    velocity_px: Tuple[float, float]              # (du/dt, dv/dt) in px/s
    salience: float
    motion_salience: float
    age_s: float
    time_since_seen_s: float
    is_coasting: bool


class HeadCommand(BaseModel):
    """Nominal 30 Hz output command emitted by the character attention controller."""
    timestamp: float = Field(default_factory=time.time)
    yaw_deg: float                                # Current commanded yaw (+ right)
    pitch_deg: float                              # Current commanded pitch (+ down)
    desired_yaw_deg: float                        # Unfiltered target yaw (+ right)
    desired_pitch_deg: float                      # Unfiltered target pitch (+ down)
    target_id: Optional[int] = None
    attention_state: AttentionState = "idle"
    perception_fps: float = 0.0
    control_hz: float = 30.0