import math
import os
from typing import Tuple


class PinholeCameraModel:
    """
    Converts pixel coordinates (u, v) into physical head angles (yaw_deg, pitch_deg).
    Conventions:
      - Positive yaw   -> to the right of the camera optical axis
      - Positive pitch -> downward below the camera optical axis
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        hfov_deg: float | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.hfov_deg = (
            hfov_deg
            if hfov_deg is not None
            else float(os.getenv("CAMERA_HFOV_DEG", "65.0"))
        )
        self.cx = width / 2.0
        self.cy = height / 2.0
        half_rad = math.radians(self.hfov_deg / 2.0)
        # Square-pixel pinhole focal length in pixels
        self.fx = (width / 2.0) / math.tan(half_rad)
        self.fy = self.fx

    def update_resolution(self, width: int, height: int) -> None:
        if width != self.width or height != self.height:
            self.__init__(width=width, height=height, hfov_deg=self.hfov_deg)

    def pixel_to_angles(self, u: float, v: float) -> Tuple[float, float]:
        """Maps image pixel (u, v) -> (yaw_deg, pitch_deg)."""
        yaw_rad = math.atan2(u - self.cx, self.fx)
        pitch_rad = math.atan2(v - self.cy, self.fy)
        return math.degrees(yaw_rad), math.degrees(pitch_rad)

    def angles_to_pixel(self, yaw_deg: float, pitch_deg: float) -> Tuple[float, float]:
        """Inverse projection (yaw_deg, pitch_deg) -> (u, v) for HUD reticle overlay."""
        u = self.cx + self.fx * math.tan(math.radians(yaw_deg))
        v = self.cy + self.fy * math.tan(math.radians(pitch_deg))
        return u, v