"""Biomechanical posture assessment and 35% bone-length ratio reliability guard."""
from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np

EPS = 1e-8
TORSO_IDX = (11, 12, 23, 24)
BILATERAL_JOINTS = (
    ("knee", (23, 25, 27), (24, 26, 28)),
    ("hip", (11, 23, 25), (12, 24, 26)),
    ("elbow", (11, 13, 15), (12, 14, 16)),
    ("shoulder", (23, 11, 13), (24, 12, 14)),
)
BONE_PAIRS = (
    (11, 13), (12, 14),
    (13, 15), (14, 16),
    (23, 25), (24, 26),
    (25, 27), (26, 28),
)


def _check_real(val, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number.")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite.")
    return out


def _conf_ok(conf: np.ndarray, indices, floor: float) -> bool:
    return all(math.isfinite(float(conf[i])) and float(conf[i]) >= floor for i in indices)


def angle_3d_deg(a: np.ndarray, pivot: np.ndarray, b: np.ndarray) -> float:
    v1, v2 = a - pivot, b - pivot
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if not (math.isfinite(n1) and math.isfinite(n2)) or n1 < EPS or n2 < EPS:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


@dataclass
class PostureSnapshot:
    frame_index: int
    pose_reliable: bool
    torso_detected: bool
    bone_distortion: float
    inverted: bool
    torso_tilt_deg: float
    shoulder_level_deg: float
    bilateral_asym_deg: float
    primary_joint: str
    primary_angle_deg: float
    rom_deg: float | None
    rom_consistency_pct: float | None
    status_level: str
    feedback_zh: str
    feedback_en: str
    joint_angles: dict = field(default_factory=dict)


class PostureAssessmentEngine:
    """Strictly causal 3D posture alignment, bilateral symmetry, 10s ROM, and bone-ratio guard."""

    def __init__(
        self, fps: float = 30.0, conf_floor: float = 0.25,
        bone_dev_limit: float = 0.35, caution_asym_deg: float = 12.0,
        alert_asym_deg: float = 22.0, bone_guard_enabled: bool = True,
    ):
        self.fps = max(float(fps), 1.0)
        self.conf_floor = float(conf_floor)
        self.caution_asym_deg, self.alert_asym_deg = 12.0, 22.0
        self.bone_dev_limit, self.bone_guard_enabled = 0.35, True
        self.rom_win_s = 10.0
        self.configure(
            caution_asym_deg=caution_asym_deg, alert_asym_deg=alert_asym_deg,
            bone_dev_limit=bone_dev_limit, bone_guard_enabled=bone_guard_enabled,
        )
        self.reset()

    def configure(
        self, *, caution_asym_deg: float | None = None, alert_asym_deg: float | None = None,
        bone_dev_limit: float | None = None, bone_guard_enabled: bool | None = None,
    ):
        caut = self.caution_asym_deg if caution_asym_deg is None else _check_real(caution_asym_deg, "caution_asym_deg")
        alrt = self.alert_asym_deg if alert_asym_deg is None else _check_real(alert_asym_deg, "alert_asym_deg")
        lim = self.bone_dev_limit if bone_dev_limit is None else _check_real(bone_dev_limit, "bone_dev_limit")
        if bone_guard_enabled is not None and not isinstance(bone_guard_enabled, (bool, np.bool_)):
            raise ValueError("bone_guard_enabled must be a boolean.")
        if not (0.0 < caut < alrt <= 90.0):
            raise ValueError(f"Require 0 < caution ({caut}) < alert ({alrt}) <= 90.")
        if not (0.05 <= lim <= 2.0):
            raise ValueError(f"Require bone_dev_limit in [0.05, 2.0], got {lim}.")
        self.caution_asym_deg, self.alert_asym_deg, self.bone_dev_limit = caut, alrt, lim
        if bone_guard_enabled is not None:
            self.bone_guard_enabled = bool(bone_guard_enabled)

    def reset(self):
        self.frame_count = 0
        self._torso_gap = 0
        self._loss_frames = math.ceil(2 * self.fps)
        self.reset_reference()
        self.reliable_frames = self.occluded_frames = self.unmeasurable_frames = self.held_frames = 0
        self.caution_frames = self.alert_frames = 0
        self.snapshots: list[PostureSnapshot] = []

    def reset_reference(self):
        """Discard the pose reference without changing past measurements or the frame index."""
        self.bone_ratio_history = [deque(maxlen=120) for _ in BONE_PAIRS]
        self.joint_history = {f"{side}_{name}": deque() for name, _, _ in BILATERAL_JOINTS for side in "LR"}
        self.ema_asym = self.ema_tilt = self.ema_level = None
        self._last_pose = self._last_asym = 0

    def _ema(self, prev, val, elapsed: int, tau_s: float = 0.35):
        if not math.isfinite(val):
            return prev if prev is not None else float("nan")
        if prev is None or not math.isfinite(prev) or elapsed > self._loss_frames:
            return float(val)
        a = 1.0 - math.exp(-elapsed / max(tau_s * self.fps, 1.0))
        return float(prev + a * (val - prev))

    def _inconsistent_pair(self, left: float, right: float) -> bool:
        shorter = min(left, right)
        return shorter < 0.05 or abs(left - right) > self.bone_dev_limit * shorter

    def _check_bones(self, world, conf, torso_len):
        ratios, deviations = {}, []
        for idx, (u, v) in enumerate(BONE_PAIRS):
            if _conf_ok(conf, (u, v), self.conf_floor) and np.isfinite(world[u]).all() and np.isfinite(world[v]).all():
                ratios[idx] = float(np.linalg.norm(world[v] - world[u])) / torso_len
        mismatch = False
        for idx, ratio in ratios.items():
            history = self.bone_ratio_history[idx]
            if len(history) >= 5:
                med = float(np.median(history))
                deviations.append(abs(ratio - med) / max(med, 0.05))
            elif self._inconsistent_pair(ratio, ratios.get(idx ^ 1, ratio)):
                mismatch = True
        return ratios, max(deviations, default=math.nan), mismatch

    def _compute_rom(self, current_t: int) -> tuple[str, float, float | None, float | None]:
        primary_joint, best_rom, angles = "none", None, None
        for name, hist in self.joint_history.items():
            while hist and (current_t - hist[0][0]) / self.fps > self.rom_win_s:
                hist.popleft()
            if len(hist) >= 5:
                values = np.asarray([v for _, v in hist])
                rom = float(np.ptp(np.percentile(values, [5, 95])))
                if best_rom is None or rom > best_rom:
                    primary_joint, best_rom, angles = name, rom, values
        if angles is None:
            return "none", float("nan"), None, None
        last_t, last_angle = self.joint_history[primary_joint][-1]
        consistency = None
        if len(angles) >= max(20, math.ceil(2 * self.fps)):
            mid = len(angles) // 2
            a, b = (float(np.ptp(np.percentile(half, [5, 95]))) for half in (angles[:mid], angles[mid:]))
            if min(a, b) >= 15.0:
                consistency = 100.0 * min(a, b) / max(a, b)
        return primary_joint, last_angle if last_t == current_t else float("nan"), best_rom, consistency

    def _record_missing(self, t: int, status: str, fb_zh: str, fb_en: str,
                        torso_detected=False, bone_dist=math.nan, inverted=False) -> PostureSnapshot:
        if status == "held":
            self.held_frames += 1
        else:
            self.occluded_frames += 1
        if not torso_detected and (status != "held" or self._torso_gap):
            self._torso_gap += 1
            if self._torso_gap == self._loss_frames:
                self.reset_reference()
        pj, pa, rom, cons = self._compute_rom(t)
        snap = PostureSnapshot(
            t, False, torso_detected, bone_dist, inverted, math.nan, math.nan, math.nan,
            pj, pa, round(rom, 1) if rom is not None else None, round(cons, 1) if cons is not None else None,
            status, fb_zh, fb_en,
        )
        self.snapshots.append(snap)
        return snap

    def hold(self) -> PostureSnapshot:
        t = self.frame_count
        self.frame_count += 1
        return self._record_missing(t, "held", "画面重复，暂停姿态更新", "Repeated frame. No new pose measurement.")

    def update(self, world: np.ndarray, confidence: np.ndarray) -> PostureSnapshot:
        t = self.frame_count
        self.frame_count += 1
        world = np.asarray(world, dtype=np.float64)
        conf = np.asarray(confidence, dtype=np.float64)

        if not (bool(np.isfinite(world[list(TORSO_IDX)]).all()) and _conf_ok(conf, TORSO_IDX, 0.15)):
            return self._record_missing(t, "occluded", "未能定位躯干，暂停姿态提示", "Torso not detected. Posture alerts paused.")

        left, right = world[11] - world[23], world[12] - world[24]
        torso_vec = 0.5 * (left + right)
        torso_len = float(np.linalg.norm(torso_vec))
        if not math.isfinite(torso_len) or torso_len < 1e-4:
            return self._record_missing(t, "occluded", "躯干长度异常，暂停姿态提示", "Invalid torso length. Posture alerts paused.")

        self._torso_gap = 0
        sh_vec = world[12] - world[11]
        if min(np.linalg.norm(sh_vec), np.linalg.norm(world[24] - world[23])) < 1e-4:
            return self._record_missing(t, "occluded", "肩点或髋点重合，暂停姿态提示",
                                        "Shoulder or hip points overlap.", torso_detected=True)
        measured, bone_dist, mismatch = self._check_bones(world, conf, torso_len)
        mismatch = mismatch or self._inconsistent_pair(np.linalg.norm(left) / torso_len, np.linalg.norm(right) / torso_len)
        raw_vert = math.degrees(math.acos(float(np.clip(np.dot(torso_vec / torso_len, [0.0, -1.0, 0.0]), -1.0, 1.0))))
        inverted = raw_vert > 120.0
        shifted = bone_dist > self.bone_dev_limit
        if not (shifted or mismatch):
            for idx, ratio in measured.items():
                self.bone_ratio_history[idx].append(ratio)
        elif self.bone_guard_enabled:
            if shifted:
                zh = f"骨长比例偏移 {bone_dist*100:.0f}%，暂停姿态提示"
                en = f"Bone-ratio shift {bone_dist*100:.0f}%. Posture alerts paused."
            else:
                zh, en = "左右骨段长度异常，暂停姿态提示", "Inconsistent segment lengths. Posture alerts paused."
            return self._record_missing(t, "occluded", zh, en, torso_detected=True,
                                        bone_dist=round(bone_dist, 4), inverted=inverted)

        joint_angles, asym_list = {}, []
        for name, (la, lp, lb), (ra, rp, rb) in BILATERAL_JOINTS:
            ang_l = angle_3d_deg(world[la], world[lp], world[lb]) if _conf_ok(conf, (la, lp, lb), self.conf_floor) else float("nan")
            ang_r = angle_3d_deg(world[ra], world[rp], world[rb]) if _conf_ok(conf, (ra, rp, rb), self.conf_floor) else float("nan")
            for side, angle in (("L", ang_l), ("R", ang_r)):
                key = f"{side}_{name}"
                joint_angles[key] = round(angle, 1) if math.isfinite(angle) else None
                if math.isfinite(angle):
                    self.joint_history[key].append((t, angle))
            if math.isfinite(ang_l) and math.isfinite(ang_r):
                asym_list.append(abs(ang_l - ang_r))

        torso_tilt_raw = (180.0 - raw_vert) if inverted else raw_vert
        sh_level_raw = math.degrees(math.atan2(abs(float(sh_vec[1])), max(math.hypot(float(sh_vec[0]), float(sh_vec[2])), EPS)))
        self.ema_tilt = self._ema(self.ema_tilt, torso_tilt_raw, t - self._last_pose)
        self.ema_level = self._ema(self.ema_level, sh_level_raw, t - self._last_pose)
        self._last_pose = t
        if asym_list:
            self.ema_asym = self._ema(self.ema_asym, float(np.mean(asym_list)), t - self._last_asym)
            self._last_asym = t
        pj, pa, rom_deg, rom_cons = self._compute_rom(t)

        self.reliable_frames += 1
        if not asym_list:
            self.unmeasurable_frames += 1
            status, cur_asym = "unmeasurable", float("nan")
            fb_zh, fb_en = "未看清成对关节，暂无法比较左右角度", "No visible joint pair for symmetry assessment."
        else:
            cur_asym = float(self.ema_asym)
            lvl_v = float(self.ema_level) if (self.ema_level is not None and math.isfinite(self.ema_level)) else 0.0
            if cur_asym > self.alert_asym_deg:
                self.alert_frames += 1
                status = "alert"
                fb_zh, fb_en = f"左右角差 {cur_asym:.0f}°，请回看两侧动作", f"Angle gap {cur_asym:.0f} deg. Review both sides."
            elif lvl_v > 18.0 and not inverted:
                self.caution_frames += 1
                status = "caution"
                fb_zh, fb_en = f"双肩倾斜 {lvl_v:.0f}°，请回看肩部位置", f"Shoulder tilt {lvl_v:.0f} deg. Check shoulder position."
            elif rom_cons is not None and rom_cons < 70.0 and rom_deg >= 20.0:
                self.caution_frames += 1
                status = "caution"
                fb_zh, fb_en = f"前后行程比 {rom_cons:.0f}%，请回看动作幅度", f"ROM ratio {rom_cons:.0f}%. Check movement range."
            elif cur_asym > self.caution_asym_deg:
                self.caution_frames += 1
                status = "caution"
                fb_zh, fb_en = f"左右角差 {cur_asym:.0f}°，超过提醒值", f"Angle gap {cur_asym:.0f} deg exceeds the caution level."
            else:
                status = "good"
                fb_zh = f"可测关节 {len(asym_list)} 对，左右平均角差 {cur_asym:.0f}°"
                fb_en = f"Joint pairs measured {len(asym_list)}. Mean gap {cur_asym:.0f} deg."

        snap = PostureSnapshot(
            t, True, True, round(bone_dist, 4), inverted,
            float(self.ema_tilt) if (self.ema_tilt is not None and math.isfinite(self.ema_tilt)) else float("nan"),
            float(self.ema_level) if (self.ema_level is not None and math.isfinite(self.ema_level)) else float("nan"),
            cur_asym, pj, pa, round(rom_deg, 1) if rom_deg is not None else None,
            round(rom_cons, 1) if rom_cons is not None else None, status, fb_zh, fb_en, joint_angles,
        )
        self.snapshots.append(snap)
        return snap

    def summary(self) -> dict:
        valid_asym = [s.bilateral_asym_deg for s in self.snapshots if s.pose_reliable and math.isfinite(s.bilateral_asym_deg)]
        valid_tilt = [s.torso_tilt_deg for s in self.snapshots if s.pose_reliable and math.isfinite(s.torso_tilt_deg)]
        valid_lvl = [s.shoulder_level_deg for s in self.snapshots if s.pose_reliable and math.isfinite(s.shoulder_level_deg)]
        last = self.snapshots[-1] if self.snapshots else None
        med_asym = float(np.median(valid_asym)) if valid_asym else None
        return {
            "frames": self.frame_count,
            "reliable_fraction": round(self.reliable_frames / max(self.frame_count, 1), 4),
            "symmetry_measurable_fraction": round(len(valid_asym) / max(self.frame_count, 1), 4),
            "occluded_or_guarded_fraction": round(self.occluded_frames / max(self.frame_count, 1), 4),
            "held_fraction": round(self.held_frames / max(self.frame_count, 1), 4),
            "unmeasurable_fraction": round(self.unmeasurable_frames / max(self.frame_count, 1), 4),
            "median_bilateral_asym_deg": round(med_asym, 2) if med_asym is not None else None,
            "median_bilateral_asym_deg_raw": med_asym,
            "median_torso_tilt_deg": round(float(np.median(valid_tilt)), 2) if valid_tilt else None,
            "median_shoulder_level_deg": round(float(np.median(valid_lvl)), 2) if valid_lvl else None,
            "primary_joint": last.primary_joint if last else "none",
            "final_rom_deg": last.rom_deg if last else None,
            "final_rom_consistency_pct": last.rom_consistency_pct if last else None,
            "inverted_majority": sum(s.inverted for s in self.snapshots if s.pose_reliable) > 0.5 * self.reliable_frames if self.reliable_frames else None,
            "caution_fraction": round(self.caution_frames / max(self.frame_count, 1), 4),
            "alert_fraction": round(self.alert_frames / max(self.frame_count, 1), 4),
        }
