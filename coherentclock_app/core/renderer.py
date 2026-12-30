"""Clean, high-contrast video HUD renderer for skeleton, 3D torso axes, trajectory, and posture cues."""
from collections import deque
from itertools import pairwise
import math
import cv2
import numpy as np

LEFT_BONES = ((11, 13), (13, 15), (11, 23), (23, 25), (25, 27))
RIGHT_BONES = ((12, 14), (14, 16), (12, 24), (24, 26), (26, 28))
MID_BONES = ((11, 12), (23, 24))
TORSO_IDX = (11, 12, 23, 24)

COL_LEFT = (182, 108, 43)
COL_RIGHT = (49, 75, 200)
COL_MID = (120, 134, 145)
COL_AXIS = (70, 178, 224)
COL_TRAIL = (132, 168, 26)
STATUS_BGR = {
    "good": (110, 158, 34),
    "caution": (38, 142, 217),
    "alert": (52, 64, 205),
    "occluded": (130, 124, 118),
    "unmeasurable": (130, 124, 118),
    "held": (130, 124, 118),
}
CONF_TIER_HUD = {
    "high": ((110, 145, 22), "HIGH"),
    "moderate": ((34, 130, 205), "MOD"),
    "low": ((110, 102, 95), "LOW"),
    "no_signal": ((88, 82, 78), "NONE"),
}


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    image_lm: np.ndarray,
    world_lm: np.ndarray,
    confidence: np.ndarray,
    hip_trail: list | deque | None = None,
    *,
    show_axes: bool = True,
    show_trail: bool = True,
) -> np.ndarray:
    """Draw left/right color-coded skeleton, 3D torso axes, and hip trajectory trail."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(min(h, w) / 360.0, 0.75)
    lw = max(2, int(round(2.4 * scale)))
    jr = max(3, int(round(3.4 * scale)))

    block = 64

    def _bounds(u, v, limit, pad):
        lo = max(0, (min(u, v) - pad) // block * block)
        hi = min(limit, (max(u, v) + pad + block) // block * block)
        return lo, hi

    def _blend_line(a, b, color, alpha, thickness):
        if a is None or b is None or alpha < 0.08:
            return
        pad = thickness + 2
        x0, x1 = _bounds(a[0], b[0], w, pad)
        y0, y1 = _bounds(a[1], b[1], h, pad)
        if x0 >= x1 or y0 >= y1:
            return
        if x1 % block:
            x0 = 0
        region = out[y0:y1, x0:x1]
        layer = region.copy()
        cv2.line(layer, (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0), color, thickness, cv2.LINE_AA)
        alpha = min(max(alpha, 0.15), 0.95)
        cv2.addWeighted(layer, alpha, region, 1.0 - alpha, 0, region)

    if show_trail and hip_trail:
        thickness = max(1, round(2.0 * scale))
        for i, (prev, curr) in enumerate(pairwise(hip_trail), 1):
            if prev is None or curr is None:
                continue
            p0 = (round(prev[0] * w), round(prev[1] * h))
            p1 = (round(curr[0] * w), round(curr[1] * h))
            _blend_line(p0, p1, COL_TRAIL, 0.25 + 0.70 * (i / len(hip_trail)), thickness)

    def _pt(j):
        if not np.isfinite(image_lm[j]).all():
            return None
        return int(round(float(image_lm[j, 0]) * w)), int(round(float(image_lm[j, 1]) * h))

    for group, col in ((MID_BONES, COL_MID), (LEFT_BONES, COL_LEFT), (RIGHT_BONES, COL_RIGHT)):
        for u, v in group:
            c = min(float(confidence[u]), float(confidence[v]))
            _blend_line(_pt(u), _pt(v), col, 0.20 + 0.75 * c, lw)

    if np.isfinite(image_lm[list(TORSO_IDX)]).all():
        hip2d = image_lm[[23, 24]].mean(axis=0)
        sh2d = image_lm[[11, 12]].mean(axis=0)
        p_hip = (int(round(float(hip2d[0]) * w)), int(round(float(hip2d[1]) * h)))
        p_sh = (int(round(float(sh2d[0]) * w)), int(round(float(sh2d[1]) * h)))
        _blend_line(p_hip, p_sh, COL_AXIS, 0.88, lw + 1)

        if show_axes and np.isfinite(world_lm[list(TORSO_IDX)]).all():
            h3 = world_lm[[23, 24]].mean(axis=0)
            s3 = world_lm[[11, 12]].mean(axis=0)
            ey = s3 - h3
            ey_n = float(np.linalg.norm(ey))
            if ey_n > 1e-5:
                ey /= ey_n
                lat = world_lm[24] - world_lm[23]
                lat = lat - float(np.dot(lat, ey)) * ey
                ex_n = float(np.linalg.norm(lat))
                if ex_n > 1e-5:
                    ex = lat / ex_n
                    ez = np.cross(ex, ey)
                    axis_px = max(18.0, 0.24 * math.hypot(p_sh[0] - p_hip[0], p_sh[1] - p_hip[1]))
                    for vec, bgr in ((ex, (60, 75, 220)), (ey, (75, 165, 40)), (ez, (210, 120, 45))):
                        end_pt = (int(round(p_hip[0] + vec[0] * axis_px)),
                                  int(round(p_hip[1] + vec[1] * axis_px)))
                        cv2.arrowedLine(out, p_hip, end_pt, bgr, max(1, lw - 1), cv2.LINE_AA, tipLength=0.28)

    for j in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        pt_xy = _pt(j)
        if pt_xy is None:
            continue
        col = COL_LEFT if j % 2 == 1 else COL_RIGHT
        if float(confidence[j]) >= 0.15:
            cv2.circle(out, pt_xy, jr, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, pt_xy, max(2, jr - 1), col, -1, cv2.LINE_AA)

    return out


def render_annotated_frame(frame_bgr: np.ndarray, image_lm: np.ndarray, world_lm: np.ndarray,
                           confidence: np.ndarray, online_state: dict, posture_snap,
                           hip_trail: list | deque, energy_hist: list | deque,
                           elapsed_s: float, offline_count: int | None = None,
                           out_width: int = 860) -> np.ndarray:
    """Compose clean video + overlay + sleek top HUD bar + bottom live telemetry strip."""
    h, w = frame_bgr.shape[:2]
    scale = out_width / float(w)
    top_h = 66
    bot_h = 96
    out_h = int(round(h * scale))
    if (top_h + out_h + bot_h) % 2 == 1:
        out_h += 1
    vis = cv2.resize(frame_bgr, (out_width, out_h), interpolation=cv2.INTER_LINEAR)
    held = posture_snap.status_level == "held"
    if not held or online_state.get("repeat_overlay"):
        vis = draw_pose_overlay(vis, image_lm, world_lm, confidence, hip_trail)

    canvas = np.full((top_h + out_h + bot_h, out_width, 3), 248, dtype=np.uint8)
    canvas[top_h:top_h + out_h, :] = vis

    canvas[:top_h, :] = (28, 40, 50)
    live_n = online_state.get("live_count", 0)
    stream = online_state.get("stream", "none").upper()
    stream_short = "EMB" if stream == "EMBEDDER" else stream
    lam = online_state.get("clock", 0.0)
    coh = online_state.get("coherence_raw", online_state.get("coherence", 0.0))
    tier = online_state.get("confidence_tier")
    if tier not in CONF_TIER_HUD:
        tier = "high" if coh >= 0.40 else ("moderate" if coh >= 0.25 else ("low" if coh > 0.0 else "no_signal"))
    act_str = "HELD" if held else ("ACTIVE" if online_state.get("is_active", False) else "IDLE")

    cv2.putText(canvas, "CoherentClock-SSM Studio", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (244, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t={elapsed_s:5.2f}s | {stream_short} | lam={lam:.2f} | Coh={coh:.3f} | {act_str}",
                (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (186, 206, 220), 1, cv2.LINE_AA)

    conf_bgr, conf_txt = CONF_TIER_HUD[tier]
    limited = online_state.get("low_visibility", online_state.get("low_torso_coverage")) and (tier != "no_signal" or live_n or offline_count)
    if limited:
        conf_bgr, conf_txt = STATUS_BGR["caution"], "LOW"
    badge_x = out_width - 255
    conf_x0, conf_x1 = badge_x - 86, badge_x - 8
    cv2.rectangle(canvas, (conf_x0, 10), (conf_x1, 56), conf_bgr, -1)
    cv2.putText(canvas, "TORSO" if limited else "CONF", (conf_x0 + 17, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (232, 242, 246), 1, cv2.LINE_AA)
    cv2.putText(canvas, conf_txt, (conf_x0 + (14 if len(conf_txt) >= 4 else 19), 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (badge_x, 10), (out_width - 14, 56), (104, 109, 0), -1)
    lbl = f"LIVE: {live_n}" if offline_count is None else f"LIVE {live_n} | FINAL {offline_count or '--'}"
    cv2.putText(canvas, lbl, (badge_x + 14, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.72 if offline_count is None else 0.62,
                (255, 255, 255), 2, cv2.LINE_AA)

    y0 = top_h + out_h
    cv2.line(canvas, (0, y0), (out_width, y0), (205, 214, 222), 2)
    st_col = STATUS_BGR.get(posture_snap.status_level, (110, 120, 130))
    cv2.rectangle(canvas, (14, y0 + 12), (24, y0 + 84), st_col, -1)

    asym_txt = f"{posture_snap.bilateral_asym_deg:.0f} deg" if math.isfinite(posture_snap.bilateral_asym_deg) else "--"
    tilt_txt = f"{posture_snap.torso_tilt_deg:.0f} deg" if math.isfinite(posture_snap.torso_tilt_deg) else "--"
    inv_tag = " (INV)" if posture_snap.inverted and posture_snap.pose_reliable else ""
    rom_txt = f"{posture_snap.rom_deg:.0f} deg" if posture_snap.rom_deg is not None else "--"
    status = "NO ALERT" if posture_snap.status_level == "good" else posture_snap.status_level.upper()
    cv2.putText(canvas, f"Posture [{status}]  Asym {asym_txt} | Tilt {tilt_txt}{inv_tag} | ROM {rom_txt}",
                (36, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 32, 44), 2, cv2.LINE_AA)
    cv2.putText(canvas, posture_snap.feedback_en[:56], (36, y0 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.54, st_col, 2, cv2.LINE_AA)

    sx0, sx1 = out_width - 216, out_width - 14
    sy0, sy1 = y0 + 14, y0 + 82
    cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (255, 255, 255), -1)
    cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (195, 206, 216), 1)
    cv2.putText(canvas, "Activity Energy", (sx0 + 8, sy0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (82, 98, 112), 1, cv2.LINE_AA)
    if energy_hist and len(energy_hist) >= 2:
        vals = list(energy_hist)
        n_v = len(vals)
        pts = []
        for i, v in enumerate(vals):
            px = int(round(sx0 + 5 + (sx1 - sx0 - 10) * (i / max(n_v - 1, 1))))
            py = int(round(sy1 - 5 - (sy1 - sy0 - 26) * float(np.clip(v, 0.0, 1.0))))
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (104, 109, 0), 2, cv2.LINE_AA)
    return canvas
