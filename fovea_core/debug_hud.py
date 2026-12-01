from typing import List, Optional, Tuple
import cv2
import numpy as np
import pygame

from fovea_core.camera_geometry import PinholeCameraModel
from fovea_core.schemas import HeadCommand, TrackState

STATE_COLORS = {
    "idle": (130, 140, 155),
    "engaging": (255, 200, 60),
    "engaged": (60, 230, 130),
    "disengaging": (255, 120, 60),
}


class DebugHUD:
    """Live 30 Hz Pygame debug visualization for active-vision tracking and head control."""

    def __init__(self, cam_w: int = 640, cam_h: int = 480, panel_w: int = 320) -> None:
        pygame.init()
        pygame.display.set_caption("Fovea-Track | 30 Hz Character Attention & Head Control HUD")
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.panel_w = panel_w
        self.screen = pygame.display.set_mode((cam_w + panel_w, cam_h))

        self.font_lg = pygame.font.SysFont("monospace", 20, bold=True)
        self.font_md = pygame.font.SysFont("monospace", 15, bold=True)
        self.font_sm = pygame.font.SysFont("monospace", 13)

    def poll_events(self) -> str:
        """Returns action string: 'quit', 'stall', 'reset', or ''."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return "quit"
                if event.key == pygame.K_p:
                    return "stall"
                if event.key == pygame.K_r:
                    return "reset"
        return ""

    def render(
        self,
        frame_bgr: Optional[np.ndarray],
        tracks: List[TrackState],
        cmd: HeadCommand,
        cam_model: PinholeCameraModel,
        stall_remaining_s: float = 0.0,
    ) -> None:
        self.screen.fill((20, 24, 30))
        state_col = STATE_COLORS.get(cmd.attention_state, (200, 200, 200))

        # 1. Left Canvas: Camera Feed + Detections/Tracks + Desired/Commanded Reticles
        if frame_bgr is not None:
            disp = frame_bgr.copy()
            if disp.shape[1] != self.cam_w or disp.shape[0] != self.cam_h:
                disp = cv2.resize(disp, (self.cam_w, self.cam_h))
            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            cam_surf = pygame.image.frombuffer(rgb.tobytes(), (self.cam_w, self.cam_h), "RGB")
            self.screen.blit(cam_surf, (0, 0))
        else:
            msg = self.font_md.render("Waiting for camera frame...", True, (180, 180, 180))
            self.screen.blit(msg, (180, self.cam_h // 2))

        # Subtle optical center crosshair
        cx, cy = self.cam_w // 2, self.cam_h // 2
        pygame.draw.line(self.screen, (90, 95, 105), (cx - 12, cy), (cx + 12, cy), 1)
        pygame.draw.line(self.screen, (90, 95, 105), (cx, cy - 12), (cx, cy + 12), 1)

        # Draw all active tracks
        for trk in tracks:
            is_selected = trk.track_id == cmd.target_id
            x1, y1, x2, y2 = [int(v) for v in trk.bbox]
            x1 = max(0, min(self.cam_w - 1, x1))
            y1 = max(0, min(self.cam_h - 1, y1))
            x2 = max(x1 + 1, min(self.cam_w, x2))
            y2 = max(y1 + 1, min(self.cam_h, y2))

            if is_selected:
                box_col = state_col
                thickness = 3
            elif trk.is_coasting:
                box_col = (180, 130, 70)
                thickness = 1
            else:
                box_col = (110, 185, 235)
                thickness = 2

            pygame.draw.rect(self.screen, box_col, (x1, y1, x2 - x1, y2 - y1), thickness)

            # Track label + salience & dynamic motion cue
            status_tag = f" COAST {trk.time_since_seen_s:.1f}s" if trk.is_coasting else ""
            label = f"ID:{trk.track_id} S:{trk.salience:.2f} M:{trk.motion_salience:.2f}{status_tag}"
            lbl_surf = self.font_sm.render(label, True, (15, 18, 22))
            pygame.draw.rect(
                self.screen, box_col, (x1, max(0, y1 - 18), lbl_surf.get_width() + 6, 18)
            )
            self.screen.blit(lbl_surf, (x1 + 3, max(0, y1 - 16)))

            # Motion salience bar along left edge of box
            bar_h = int((y2 - y1) * trk.motion_salience)
            if bar_h > 2:
                pygame.draw.rect(
                    self.screen, (255, 95, 140), (max(0, x1 - 5), y2 - bar_h, 4, bar_h)
                )

        # Project desired and commanded head angles back onto image plane
        u_des, v_des = cam_model.angles_to_pixel(cmd.desired_yaw_deg, cmd.desired_pitch_deg)
        u_cmd, v_cmd = cam_model.angles_to_pixel(cmd.yaw_deg, cmd.pitch_deg)
        p_des = (int(np.clip(u_des, 0, self.cam_w - 1)), int(np.clip(v_des, 0, self.cam_h - 1)))
        p_cmd = (int(np.clip(u_cmd, 0, self.cam_w - 1)), int(np.clip(v_cmd, 0, self.cam_h - 1)))

        # Connecting line between current head aim and desired target
        pygame.draw.line(self.screen, (255, 220, 90), p_cmd, p_des, 2)

        # Desired target marker (+ in yellow)
        pygame.draw.line(self.screen, (255, 220, 90), (p_des[0] - 10, p_des[1]), (p_des[0] + 10, p_des[1]), 2)
        pygame.draw.line(self.screen, (255, 220, 90), (p_des[0], p_des[1] - 10), (p_des[0], p_des[1] + 10), 2)

        # Commanded head gaze reticle (O in state color)
        pygame.draw.circle(self.screen, state_col, p_cmd, 14, 3)
        pygame.draw.circle(self.screen, state_col, p_cmd, 3)

        if stall_remaining_s > 0.0:
            banner = self.font_md.render(
                f"PERCEPTION STALL TEST ({stall_remaining_s:.1f}s) - 30Hz COASTING",
                True,
                (255, 255, 255),
            )
            pygame.draw.rect(self.screen, (190, 45, 45), (10, 10, banner.get_width() + 14, 26))
            self.screen.blit(banner, (17, 14))

        # 2. Right Canvas: Telemetry & Virtual 2-DOF Head Radar
        px0 = self.cam_w
        pygame.draw.line(self.screen, (55, 62, 75), (px0, 0), (px0, self.cam_h), 2)

        # State Badge
        pygame.draw.rect(self.screen, state_col, (px0 + 16, 16, self.panel_w - 32, 38), border_radius=6)
        st_txt = self.font_lg.render(f"STATE: {cmd.attention_state.upper()}", True, (15, 18, 22))
        self.screen.blit(st_txt, (px0 + 28, 24))

        # Virtual 2-DOF Head Aim Radar (Yaw [-60..60], Pitch [-40..40])
        rcx = px0 + self.panel_w // 2
        rcy = 155
        rw, rh = 240, 150
        pygame.draw.rect(self.screen, (30, 35, 44), (rcx - rw // 2, rcy - rh // 2, rw, rh), border_radius=6)
        pygame.draw.rect(self.screen, (70, 80, 95), (rcx - rw // 2, rcy - rh // 2, rw, rh), 1, border_radius=6)
        pygame.draw.line(self.screen, (60, 68, 80), (rcx - rw // 2, rcy), (rcx + rw // 2, rcy), 1)
        pygame.draw.line(self.screen, (60, 68, 80), (rcx, rcy - rh // 2), (rcx, rcy + rh // 2), 1)

        def radar_pt(yaw: float, pitch: float) -> Tuple[int, int]:
            rx = rcx + int(np.clip(yaw / 60.0, -1.0, 1.0) * (rw // 2 - 10))
            ry = rcy + int(np.clip(pitch / 40.0, -1.0, 1.0) * (rh // 2 - 10))
            return rx, ry

        rp_des = radar_pt(cmd.desired_yaw_deg, cmd.desired_pitch_deg)
        rp_cmd = radar_pt(cmd.yaw_deg, cmd.pitch_deg)
        pygame.draw.line(self.screen, (255, 220, 90), rp_cmd, rp_des, 2)
        pygame.draw.circle(self.screen, (255, 220, 90), rp_des, 5)
        pygame.draw.circle(self.screen, state_col, rp_cmd, 9, 2)

        # Telemetry Text Lines
        lines = [
            f"Target ID   : {cmd.target_id if cmd.target_id is not None else 'None'}",
            f"Active Trks : {len(tracks)}",
            "",
            f"Cmd Yaw     : {cmd.yaw_deg:+6.2f} deg",
            f"Des Yaw     : {cmd.desired_yaw_deg:+6.2f} deg",
            f"Cmd Pitch   : {cmd.pitch_deg:+6.2f} deg",
            f"Des Pitch   : {cmd.desired_pitch_deg:+6.2f} deg",
            "",
            f"Command Loop: {cmd.control_hz:5.1f} Hz",
            f"Perception  : {cmd.perception_fps:5.1f} FPS",
        ]
        y_cursor = 250
        for line in lines:
            if line:
                surf = self.font_md.render(line, True, (225, 232, 240))
                self.screen.blit(surf, (px0 + 20, y_cursor))
            y_cursor += 20

        hint = self.font_sm.render("[P] Stall 1.5s  [R] Reset  [Q] Quit", True, (140, 150, 165))
        self.screen.blit(hint, (px0 + 16, self.cam_h - 24))

        pygame.display.flip()

    def close(self) -> None:
        pygame.quit()