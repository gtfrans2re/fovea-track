import math
from typing import Tuple


class HeadController:
    """
    Smooth, speed- and acceleration-limited 2-DOF head controller (yaw_deg, pitch_deg).
    Eliminates jitter via deadband filtering and prevents instantaneous snapping.
    """

    def __init__(
        self,
        max_vel_deg_s: float = 95.0,
        max_accel_deg_s2: float = 340.0,
        deadband_deg: float = 0.35,
        yaw_limits: Tuple[float, float] = (-75.0, 75.0),
        pitch_limits: Tuple[float, float] = (-45.0, 45.0),
    ) -> None:
        self.max_vel = max_vel_deg_s
        self.max_accel = max_accel_deg_s2
        self.deadband = deadband_deg
        self.yaw_limits = yaw_limits
        self.pitch_limits = pitch_limits

        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.vel_yaw = 0.0
        self.vel_pitch = 0.0

    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    def _step_axis(
        self,
        pos: float,
        vel: float,
        target: float,
        dt: float,
        vel_scale: float = 1.0,
    ) -> Tuple[float, float]:
        err = target - pos
        if abs(err) < self.deadband and abs(vel) < 1.0:
            return pos, 0.0

        max_v = self.max_vel * vel_scale
        # Braking profile: v_desired = sign(err) * min(max_v, sqrt(2 * a * |err|))
        braking_v = math.sqrt(2.0 * self.max_accel * abs(err))
        desired_v = math.copysign(min(max_v, braking_v), err)

        dv = desired_v - vel
        max_dv = self.max_accel * dt
        dv = self._clamp(dv, -max_dv, max_dv)
        new_vel = vel + dv

        new_pos = pos + new_vel * dt
        # Prevent overshoot across target
        if (target - pos) * (target - new_pos) < 0.0:
            new_pos = target
            new_vel = 0.0

        return new_pos, new_vel

    def step(
        self,
        desired_yaw_deg: float,
        desired_pitch_deg: float,
        dt: float,
        is_idle: bool = False,
    ) -> Tuple[float, float]:
        target_yaw = 0.0 if is_idle else self._clamp(desired_yaw_deg, *self.yaw_limits)
        target_pitch = 0.0 if is_idle else self._clamp(desired_pitch_deg, *self.pitch_limits)
        vel_scale = 0.45 if is_idle else 1.0

        self.yaw_deg, self.vel_yaw = self._step_axis(
            self.yaw_deg, self.vel_yaw, target_yaw, dt, vel_scale
        )
        self.pitch_deg, self.vel_pitch = self._step_axis(
            self.pitch_deg, self.vel_pitch, target_pitch, dt, vel_scale
        )
        return self.yaw_deg, self.pitch_deg