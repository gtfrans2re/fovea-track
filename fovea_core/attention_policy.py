from typing import List, Optional, Tuple
from fovea_core.schemas import AttentionState, TrackState


class AttentionPolicy:
    """
    Explicit 4-state character attention policy with anti-flicker hysteresis:
      - idle        : No active target.
      - engaging    : Target selected; slewing and confirming stability (0.45 s).
      - engaged     : Target locked and followed.
      - disengaging : Active target occluded/lost; coasting up to 1.80 s before idle.
    """

    def __init__(
        self,
        min_acquire_salience: float = 0.16,
        engage_confirm_s: float = 0.45,
        min_hold_s: float = 1.20,
        switch_margin: float = 0.22,
        challenger_dwell_s: float = 0.85,
        occlusion_timeout_s: float = 1.80,
    ) -> None:
        self.min_acquire_salience = min_acquire_salience
        self.engage_confirm_s = engage_confirm_s
        self.min_hold_s = min_hold_s
        self.switch_margin = switch_margin
        self.challenger_dwell_s = challenger_dwell_s
        self.occlusion_timeout_s = occlusion_timeout_s

        self.state: AttentionState = "idle"
        self.target_id: Optional[int] = None
        self.selected_at: float = 0.0
        self.engaging_since: float = 0.0

        self.challenger_id: Optional[int] = None
        self.challenger_since: float = 0.0

    def step(
        self, tracks: List[TrackState], now: float, angle_error_deg: float
    ) -> Tuple[AttentionState, Optional[TrackState]]:
        by_id = {t.track_id: t for t in tracks}
        visible = [
            t
            for t in tracks
            if not t.is_coasting and t.salience >= self.min_acquire_salience
        ]
        visible.sort(key=lambda t: t.salience, reverse=True)

        # 1. IDLE: acquire highest-salience visible target
        if self.state == "idle" or self.target_id is None:
            self.target_id = None
            self.challenger_id = None
            if visible:
                best = visible[0]
                self.target_id = best.track_id
                self.selected_at = now
                self.engaging_since = now
                self.state = "engaging"
                return self.state, best
            self.state = "idle"
            return self.state, None

        active = by_id.get(self.target_id)

        # 2. Target completely expired from tracker -> drop to idle
        if active is None:
            self.target_id = None
            self.challenger_id = None
            self.state = "idle"
            return self.state, None

        # 3. Check for occlusion / loss -> transition to disengaging (while coasting)
        if active.is_coasting:
            if active.time_since_seen_s >= self.occlusion_timeout_s:
                self.target_id = None
                self.challenger_id = None
                self.state = "idle"
                return self.state, None
            self.state = "disengaging"
            return self.state, active

        # 4. Target is visible again after short occlusion -> re-acquire seamlessly!
        if self.state == "disengaging":
            self.state = "engaged"
            self.challenger_id = None

        # 5. Evaluate challenger switching (after minimum hold window)
        held_for = now - self.selected_at
        if held_for >= self.min_hold_s and visible:
            best_other = next((t for t in visible if t.track_id != self.target_id), None)
            if best_other is not None and (
                best_other.salience - active.salience
            ) >= self.switch_margin:
                if self.challenger_id != best_other.track_id:
                    self.challenger_id = best_other.track_id
                    self.challenger_since = now
                elif (now - self.challenger_since) >= self.challenger_dwell_s:
                    # Confirmed intentional switch (e.g. second person waving distinctly)
                    self.target_id = best_other.track_id
                    self.selected_at = now
                    self.engaging_since = now
                    self.challenger_id = None
                    self.state = "engaging"
                    return self.state, best_other
            else:
                self.challenger_id = None
        else:
            self.challenger_id = None

        # 6. Confirm engagement once gaze settles or dwell completes
        if self.state == "engaging":
            dwell = now - self.engaging_since
            if (dwell >= self.engage_confirm_s and angle_error_deg <= 12.0) or dwell >= 0.90:
                self.state = "engaged"

        return self.state, active