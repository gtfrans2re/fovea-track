import json
import math
import os
import time
from pathlib import Path
import numpy as np
import psutil

from fovea_core.attention_policy import AttentionPolicy
from fovea_core.camera_geometry import PinholeCameraModel
from fovea_core.debug_hud import DebugHUD
from fovea_core.head_controller import HeadController
from fovea_core.perception_worker import PerceptionWorker
from fovea_core.schemas import HeadCommand
from fovea_core.tracker import MultiTargetTracker

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmd_log_path = LOG_DIR / "head_commands.jsonl"
    summary_path = LOG_DIR / "session_summary.json"

    cam_model = PinholeCameraModel(640, 480)
    perception = PerceptionWorker()
    tracker = MultiTargetTracker(max_coast_s=1.85, max_match_dist_px=150.0)
    policy = AttentionPolicy()
    controller = HeadController(max_vel_deg_s=95.0, max_accel_deg_s2=340.0)
    hud = DebugHUD(cam_w=640, cam_h=480, panel_w=320)

    perception.start()
    print("[FoveaTrack] 30 Hz attention & head-control loop active. Press Q in HUD to exit.")

    target_hz = 30.0
    target_dt = 1.0 / target_hz
    hz_ema = 30.0
    hz_samples = []
    perc_fps_samples = []
    state_counts = {"idle": 0, "engaging": 0, "engaged": 0, "disengaging": 0}

    stall_until = 0.0
    last_snap = None
    last_frame = None
    prev_tick = time.perf_counter()

    try:
        with open(cmd_log_path, "w", encoding="utf-8") as log_f:
            while True:
                tick_start = time.perf_counter()
                dt = max(tick_start - prev_tick, 1e-4)
                prev_tick = tick_start
                inst_hz = 1.0 / dt
                hz_ema = 0.90 * hz_ema + 0.10 * min(inst_hz, 60.0)
                hz_samples.append(hz_ema)

                now = time.time()
                action = hud.poll_events()
                if action == "quit":
                    break
                elif action == "stall":
                    stall_until = now + 1.5
                elif action == "reset":
                    tracker = MultiTargetTracker(max_coast_s=1.85, max_match_dist_px=150.0)
                    policy = AttentionPolicy()
                    controller = HeadController(max_vel_deg_s=95.0, max_accel_deg_s2=340.0)

                # Non-blocking fetch of latest perception snapshot (unless testing stall)
                stall_rem = max(0.0, stall_until - now)
                if stall_rem <= 0.0:
                    snap, frame = perception.get_latest()
                    if snap is not None:
                        last_snap = snap
                    if frame is not None:
                        last_frame = frame

                if last_snap is not None:
                    cam_model.update_resolution(last_snap.frame_width, last_snap.frame_height)
                    perc_fps_samples.append(last_snap.perception_fps)
                    tracks = tracker.step(
                        dt=dt,
                        now=now,
                        detections=last_snap.detections,
                        seq_id=last_snap.seq_id,
                        frame_w=last_snap.frame_width,
                        frame_h=last_snap.frame_height,
                    )
                else:
                    tracks = []

                # Compute provisional angle error to active target for engagement confirmation
                active_prev = next((t for t in tracks if t.track_id == policy.target_id), None)
                if active_prev is not None:
                    des_y_tmp, des_p_tmp = cam_model.pixel_to_angles(*active_prev.aim_point)
                    err_deg = math.hypot(
                        des_y_tmp - controller.yaw_deg, des_p_tmp - controller.pitch_deg
                    )
                else:
                    err_deg = 0.0

                att_state, selected = policy.step(tracks, now=now, angle_error_deg=err_deg)
                state_counts[att_state] += 1

                if selected is not None:
                    desired_yaw, desired_pitch = cam_model.pixel_to_angles(*selected.aim_point)
                else:
                    desired_yaw, desired_pitch = 0.0, 0.0

                cmd_yaw, cmd_pitch = controller.step(
                    desired_yaw_deg=desired_yaw,
                    desired_pitch_deg=desired_pitch,
                    dt=dt,
                    is_idle=(att_state == "idle"),
                )

                cmd = HeadCommand(
                    timestamp=now,
                    yaw_deg=round(cmd_yaw, 2),
                    pitch_deg=round(cmd_pitch, 2),
                    desired_yaw_deg=round(desired_yaw, 2),
                    desired_pitch_deg=round(desired_pitch, 2),
                    target_id=selected.track_id if selected is not None else None,
                    attention_state=att_state,
                    perception_fps=last_snap.perception_fps if last_snap else 0.0,
                    control_hz=round(hz_ema, 1),
                )
                log_f.write(cmd.model_dump_json() + "\n")

                hud.render(
                    frame_bgr=last_frame,
                    tracks=tracks,
                    cmd=cmd,
                    cam_model=cam_model,
                    stall_remaining_s=stall_rem,
                )

                elapsed = time.perf_counter() - tick_start
                sleep_s = target_dt - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        summary = {
            "total_ticks": len(hz_samples),
            "mean_control_hz": round(float(np.mean(hz_samples)), 2) if hz_samples else 0.0,
            "mean_perception_fps": round(float(np.mean(perc_fps_samples)), 2) if perc_fps_samples else 0.0,
            "state_tick_distribution": state_counts,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_mb": round(psutil.virtual_memory().used / (1024 * 1024), 1),
        }
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
        print("\n=== Fovea-Track Session Summary ===")
        print(json.dumps(summary, indent=2))

        hud.close()
        perception.stop()
        os._exit(0)

if __name__ == "__main__":
    main()