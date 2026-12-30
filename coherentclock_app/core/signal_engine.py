"""Offline (K=2) and Strictly-Causal Online (K=3) CoherentClock-SSM Signal Engine."""
from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np

EPS = 1e-8
FAST_SIGMA_S = 0.04
ENVELOPE_SIGMA_S = 0.50
SVD_RANK = 6
ANCHOR_RANK = 12
ANCHOR_COUNT = 96
SAMPLES_OFFLINE = 1024
SAMPLES_ONLINE = 512
CLOCKS = (0.0, 1.0)
ONLINE_CLOCKS = (0.0, 0.5, 1.0)
PERIOD_BOUNDS_S = (0.22, 8.0)
POSE_COVERAGE_FLOOR = 0.70
CONFIDENCE_HIGH_MIN = 0.40
CONFIDENCE_MODERATE_MIN = 0.25

LIMBS = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28], dtype=int)
TORSO = np.array([11, 12, 23, 24], dtype=int)
JOINT_TRIPLES = np.array([
    [11, 13, 15], [12, 14, 16], [23, 25, 27], [24, 26, 28],
    [23, 11, 13], [24, 12, 14], [11, 23, 25], [12, 24, 26],
], dtype=int)


def classify_count_confidence(coherence: float) -> str:
    """Map coherence score to calibration-frozen reliability tier."""
    try:
        val = float(coherence)
    except (TypeError, ValueError):
        return "no_signal"
    if not math.isfinite(val) or val <= 0.0:
        return "no_signal"
    if val >= CONFIDENCE_HIGH_MIN:
        return "high"
    if val >= CONFIDENCE_MODERATE_MIN:
        return "moderate"
    return "low"


@dataclass(frozen=True)
class OfflineConfig:
    """Calibration-fixed hyperparameters for dual-endpoint offline counting."""
    slow_sigma_s: float = 3.0
    absolute_noise_floor: float = 0.015
    jitter_multiplier: float = 1.5
    tangent_weight: float = 0.35
    fundamental_ratio: float = 0.65


@dataclass(frozen=True)
class OnlineConfig:
    """Strictly-causal streaming configuration (past-window DoG + rank-12 anchor SVD + K=3 clocks)."""
    window_s: float = 24.0
    stride_s: float = 0.35
    tick_offset: float = 0.50
    coherence_min: float = 0.12
    pause_gate: bool = True
    clocks_grid: tuple[float, ...] = ONLINE_CLOCKS


@dataclass(frozen=True)
class Candidate:
    stream: str
    clock: float | None
    cycles: float
    score: float


@dataclass
class Oscillation:
    values: np.ndarray
    envelope: np.ndarray
    jitter: float
    steps: np.ndarray


@dataclass
class ClipResult:
    count: int
    cycles_continuous: float
    selected_stream: str
    selected_clock: float | None
    coherence: float
    pose_coverage: float
    embedder_candidate: Candidate | None
    pose_candidate: Candidate | None
    envelope: np.ndarray | None
    gate_threshold: float
    linear_clock: np.ndarray | None
    arc_clock: np.ndarray | None

    @property
    def confidence_tier(self) -> str:
        return classify_count_confidence(self.coherence)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), EPS)


def _joint_cosines(positions: np.ndarray) -> np.ndarray:
    first, pivot, last = positions[:, JOINT_TRIPLES].transpose((2, 0, 1, 3))
    return np.clip((_unit(first - pivot) * _unit(last - pivot)).sum(axis=-1), -1.0, 1.0)


def extract_canonical_body(image: np.ndarray, world: np.ndarray, confidence: np.ndarray):
    """Combine 36 torso-relative coordinates with eight joint cosines."""
    weights = np.clip(np.nan_to_num(confidence), 0.0, 1.0)
    hip_center = world[:, [23, 24]].mean(axis=1)
    longitudinal = world[:, [11, 12]].mean(axis=1) - hip_center
    torso_length = np.linalg.norm(longitudinal, axis=1)
    ey = _unit(longitudinal)
    lateral = world[:, 24] - world[:, 23]
    lateral = lateral - (lateral * ey).sum(axis=1, keepdims=True) * ey
    ex = _unit(lateral)
    basis = np.stack((ex, ey, np.cross(ex, ey)), axis=2)
    coords = ((world - hip_center[:, None]) @ basis) / np.maximum(torso_length, EPS)[:, None, None]
    reliable = np.isfinite(torso_length) & (torso_length > EPS) & (np.linalg.norm(lateral, axis=1) > EPS)
    torso_conf = weights[:, TORSO].mean(axis=1) * reliable
    feats = np.column_stack((coords[:, LIMBS].reshape(len(image), -1), _joint_cosines(world)))
    qual = np.column_stack((np.repeat(weights[:, LIMBS], 3, axis=1), weights[:, JOINT_TRIPLES].min(axis=2)))
    qual = qual * torso_conf[:, None] * np.isfinite(feats)
    return np.nan_to_num(feats).astype(np.float32), qual.astype(np.float32)


def build_offline_pose_features(image: np.ndarray, world: np.ndarray, confidence: np.ndarray, aspect: float):
    """Build 49D 6-DoF pose feature sequence (44D canonical 3D + 5D 2D root translation/scale)."""
    image, world, confidence = image.astype(np.float32), world.astype(np.float32), confidence.astype(np.float32)
    frame_covered = np.isfinite(world[:, TORSO]).all(axis=(1, 2))
    body, body_q = extract_canonical_body(image, world, confidence)
    body = np.column_stack((body[:, :36] / np.sqrt(36.0), body[:, 36:] / np.sqrt(8.0)))

    metric_2d = image * np.array([aspect, 1.0], dtype=np.float32)
    hips = metric_2d[:, [23, 24]].mean(axis=1)
    shoulders = metric_2d[:, [11, 12]].mean(axis=1)
    length = np.linalg.norm(shoulders - hips, axis=1)
    torso_conf = confidence[:, TORSO].min(axis=1)
    reliable = frame_covered & (torso_conf >= 0.15) & (length > EPS)
    median = float(np.median(length[reliable])) if reliable.any() else 1.0
    root = np.column_stack((hips / median, shoulders / median, np.log(np.maximum(length / median, EPS)))) / np.sqrt(5.0)

    values = np.column_stack((body, np.nan_to_num(root))).astype(np.float32)
    quality = np.column_stack((body_q, np.repeat((torso_conf * reliable)[:, None], 5, axis=1))).astype(np.float32)
    filled = np.zeros_like(values, dtype=np.float32)
    t_idx = np.arange(len(values))
    for col in range(values.shape[1]):
        vis = (quality[:, col] >= 0.15) & np.isfinite(values[:, col])
        if np.any(vis):
            filled[:, col] = np.interp(t_idx, t_idx[vis], values[vis, col])
    filled -= np.median(filled, axis=0)
    return filled, quality, float(frame_covered.mean())


def _gaussian_1d(values: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, round(4.0 * sigma))
    return cv2.GaussianBlur(
        values.astype(np.float32), (1, 2 * radius + 1), sigmaX=0, sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE,
    )


def dog_bandpass(values: np.ndarray, fps: float, slow_sigma_s: float) -> np.ndarray:
    return _gaussian_1d(values, FAST_SIGMA_S * fps) - _gaussian_1d(values, slow_sigma_s * fps)


def motion_subspace(values: np.ndarray, rank: int = SVD_RANK) -> np.ndarray:
    k = min(rank, *values.shape)
    if len(values) < values.shape[1]:
        energy, dirs = np.linalg.eigh(values @ values.T)
        return np.ascontiguousarray(dirs[:, -k:] * np.sqrt(np.maximum(energy[-k:], 0.0)))
    _, dirs = np.linalg.eigh(values.T @ values)
    return values @ dirs[:, -k:]


def anchor_subspace(values: np.ndarray, rank: int = ANCHOR_RANK) -> np.ndarray:
    """Rank-k causal subspace projection using 96 evenly-spaced past anchors when T > 96 and D > 64."""
    t_len, dim = values.shape
    k = min(rank, t_len, dim)
    if t_len <= ANCHOR_COUNT or dim <= 64:
        return motion_subspace(values, rank)
    sub = values[np.linspace(0, t_len - 1, ANCHOR_COUNT, dtype=int)]
    evals, evecs = np.linalg.eigh(sub @ sub.T)
    basis = (sub.T @ evecs[:, -k:]) / np.sqrt(np.maximum(evals[-k:], 1e-12))[None, :]
    return np.ascontiguousarray(values @ basis, dtype=np.float32)


def prepare_oscillation(values: np.ndarray, fps: float, use_svd: bool = True) -> Oscillation:
    proj = motion_subspace(values) if use_svd else values
    en_sq = np.sum(proj ** 2, axis=1)
    env = np.sqrt(np.maximum(_gaussian_1d(en_sq[:, None], ENVELOPE_SIGMA_S * fps)[:, 0], 0.0))
    jitter = float(np.median(np.linalg.norm(np.diff(proj, n=2, axis=0), axis=1)) / np.sqrt(6)) if len(proj) >= 3 else 0.0
    steps = np.linalg.norm(np.diff(proj, axis=0, prepend=proj[:1]), axis=1)
    return Oscillation(proj, env, jitter, steps)


def active_clocks(motion: Oscillation, fps: float, floor: float, multiplier: float):
    threshold = max(floor, multiplier * motion.jitter, EPS)
    weights = np.clip((motion.envelope - threshold) / threshold, 0.0, 1.0)
    active_seconds = float(weights.sum(dtype=np.float64) / fps)
    linear = np.cumsum(weights, dtype=np.float64)
    linear -= linear[0]
    if linear[-1] < EPS or active_seconds < PERIOD_BOUNDS_S[0]:
        return None
    arc = np.cumsum(weights * np.maximum(motion.steps - motion.jitter, 0.0), dtype=np.float64)
    linear /= linear[-1]
    arc = arc / arc[-1] if arc[-1] > EPS else linear.copy()
    return linear, arc, active_seconds, threshold


def _measure_clock_candidate(
    motion: Oscillation, clocks, mix: float | None, stream: str,
    tangent_weight: float, fundamental_ratio: float, samples: int,
) -> Candidate | None:
    linear, arc, active_seconds, _ = clocks
    clock = np.linspace(0, 1, len(linear)) if mix is None else (1.0 - mix) * linear + mix * arc
    adv = np.flatnonzero(np.diff(clock) > 0)
    if not len(adv):
        return None
    points = np.r_[adv[0], adv + 1]
    knots = clock[points]
    grid = np.arange(samples) / samples
    right = np.clip(np.searchsorted(knots, grid, side="right"), 1, len(knots) - 1)
    left = right - 1
    w = ((grid - knots[left]) / (knots[right] - knots[left]))[:, None].astype(np.float32)
    vals = motion.values[points[left]] * (1.0 - w) + motion.values[points[right]] * w
    active_time = np.interp(grid, knots, linear[points]) * active_seconds

    center = vals - vals.mean(axis=0)
    rms = math.sqrt(float(np.mean(np.sum(center ** 2, axis=1))))
    if rms <= EPS:
        return None
    state = center / rms
    if tangent_weight:
        padded = np.pad(_gaussian_1d(center, 1.25), ((1, 1), (0, 0)), mode="edge")
        tangent = padded[2:] - padded[:-2]
        t_rms = math.sqrt(float(np.mean(np.sum(tangent ** 2, axis=1))))
        state = np.column_stack((state, tangent_weight * tangent / max(t_rms, EPS)))

    max_lag = int(0.70 * samples)
    spec = np.fft.rfft(state, n=2 * samples, axis=0)
    power = np.einsum("ij,ij->i", spec.real, spec.real) + np.einsum("ij,ij->i", spec.imag, spec.imag)
    cov = np.fft.irfft(power, n=2 * samples)[:max_lag + 2]
    cov /= samples - np.arange(max_lag + 2)
    corr = cov / max(cov[0], EPS)

    peaks = np.flatnonzero((corr[1:-1] >= corr[:-2]) & (corr[1:-1] > corr[2:]) & (corr[1:-1] > 0)) + 1
    if not len(peaks):
        return None
    periods = np.array([np.median(active_time[lag:] - active_time[:-lag]) for lag in peaks])
    peaks = peaks[(periods >= PERIOD_BOUNDS_S[0]) & (periods <= PERIOD_BOUNDS_S[1])]
    if not len(peaks):
        return None

    height = corr[peaks]
    shoulders = [max(corr[max(0, lag - max(2, lag // 2)):lag].min(), corr[lag + 1:lag + max(2, lag // 2) + 1].min()) for lag in peaks]
    prom = np.maximum(height - np.asarray(shoulders), 0.0)
    eligible = prom >= 0.08
    if not eligible.any():
        return None
    coh = (height + prom) * 0.5 * np.sqrt(1.0 - peaks / samples)
    l_val, r_val = corr[peaks - 1], corr[peaks + 1]
    curv = 2.0 * (l_val - 2.0 * height + r_val)
    shift = np.divide(l_val - r_val, curv, out=np.zeros_like(height), where=np.abs(curv) > EPS)
    sublag = peaks + np.clip(shift, -0.5, 0.5)
    idx = int(np.flatnonzero(eligible & (coh >= fundamental_ratio * coh[eligible].max()))[0])
    return Candidate(stream, mix, float(samples / sublag[idx]), float(coh[idx]))


def select_stream_candidate(
    motion: Oscillation, fps: float, stream: str, cfg: OfflineConfig,
    samples: int = SAMPLES_OFFLINE, clocks_grid: tuple[float | None, ...] = CLOCKS,
):
    clocks = active_clocks(motion, fps, cfg.absolute_noise_floor, cfg.jitter_multiplier)
    if clocks is None:
        return None, None
    options = [
        c for mix in clocks_grid
        if (c := _measure_clock_candidate(motion, clocks, mix, stream, cfg.tangent_weight, cfg.fundamental_ratio, samples)) is not None
    ]
    return max(options, key=lambda o: (o.score, -(o.clock or 0.0)), default=None), clocks


def choose_dual_candidate(emb_cand: Candidate | None, pose_cand: Candidate | None, pose_coverage: float):
    if pose_coverage < POSE_COVERAGE_FLOOR:
        return emb_cand
    if pose_cand is None:
        return emb_cand
    if emb_cand is None:
        return pose_cand
    return pose_cand if pose_cand.score >= emb_cand.score else emb_cand


def count_offline_clip(
    embeddings: np.ndarray, image: np.ndarray, world: np.ndarray, confidence: np.ndarray,
    aspect: float, fps: float, mode: str = "dual", cfg: OfflineConfig | None = None,
    clocks_grid: tuple[float | None, ...] = CLOCKS, use_svd: bool = True,
) -> ClipResult:
    """Use (None,) for the matched uniform-time control, retaining the activity-period filter."""
    cfg = cfg or OfflineConfig()
    pose_vals, _, pose_cov = build_offline_pose_features(image, world, confidence, aspect)
    mot_e = prepare_oscillation(dog_bandpass(embeddings.astype(np.float32), fps, cfg.slow_sigma_s), fps, use_svd=use_svd)
    mot_p = prepare_oscillation(dog_bandpass(pose_vals, fps, cfg.slow_sigma_s), fps, use_svd=use_svd)
    cand_e, clk_e = select_stream_candidate(mot_e, fps, "embedder", cfg, SAMPLES_OFFLINE, clocks_grid)
    cand_p, clk_p = select_stream_candidate(mot_p, fps, "pose", cfg, SAMPLES_OFFLINE, clocks_grid)

    if mode == "embedder":
        chosen = cand_e
    elif mode == "pose":
        chosen = cand_p if pose_cov >= POSE_COVERAGE_FLOOR else None
    else:
        chosen = choose_dual_candidate(cand_e, cand_p, pose_cov)

    if chosen is None:
        return ClipResult(0, 0.0, "none", 0.0, 0.0, pose_cov, cand_e, cand_p, None, 0.0, None, None)
    mot_sel = mot_p if chosen.stream == "pose" else mot_e
    clk_sel = clk_p if chosen.stream == "pose" else clk_e
    return ClipResult(
        count=int(round(chosen.cycles)), cycles_continuous=chosen.cycles,
        selected_stream=chosen.stream, selected_clock=chosen.clock,
        coherence=chosen.score, pose_coverage=pose_cov,
        embedder_candidate=cand_e, pose_candidate=cand_p,
        envelope=mot_sel.envelope, gate_threshold=clk_sel[3] if clk_sel else 0.0,
        linear_clock=clk_sel[0] if clk_sel else None, arc_clock=clk_sel[1] if clk_sel else None,
    )


class OnlineCoherentClockCounter:
    """Strictly causal streaming counter (past-window DoG + rank-12 anchor SVD + K=3 clocks)."""

    def __init__(
        self, fps: float = 30.0, mode: str = "dual",
        base_cfg: OfflineConfig | None = None, online_cfg: OnlineConfig | None = None,
    ):
        self.fps = max(float(fps), 1.0)
        self.mode = mode
        self.base_cfg = base_cfg or OfflineConfig()
        self.online_cfg = online_cfg or OnlineConfig()
        self.reset()

    def reset(self):
        self.t = 0
        self.max_win = max(16, int(round(self.online_cfg.window_s * self.fps)))
        self.stride = max(1, int(round(self.online_cfg.stride_s * self.fps)))
        self.min_frames = max(8, int(math.ceil(0.6 * self.fps)))

        self.torso_lengths = deque(maxlen=600)
        self.last_pose = np.zeros(49, dtype=np.float32)
        self.has_pose = np.zeros(49, dtype=bool)
        self.covered_frames = self.visible_frames = 0

        self.win_raw_e = deque(maxlen=self.max_win)
        self.win_raw_p = deque(maxlen=self.max_win)

        self.live_count = 0
        self.acc_cycles_before_win = 0.0
        self.last_win_start = 0
        self.handoff_w_start = 0
        self.handoff_end_t = -1
        self.handoff_cycles = 0.0
        self.handoff_banked_frac = 0.0
        self.prev_update_t = -1

        self.selected_stream = "none"
        self.selected_clock = 0.0
        self.coherence = 0.0
        self.is_active = False
        self.energy_norm = 0.0

        self.raw_emb, self.raw_img, self.raw_world, self.raw_conf = [], [], [], []
        self.aspect = 1.333

    def _causal_pose_frame(self, image_1: np.ndarray, world_1: np.ndarray, conf_1: np.ndarray, aspect: float) -> np.ndarray:
        self.aspect = float(aspect)
        img_b, wld_b, cnf_b = image_1[None, ...].astype(np.float32), world_1[None, ...].astype(np.float32), conf_1[None, ...].astype(np.float32)
        covered = bool(np.isfinite(wld_b[0, TORSO]).all())
        if covered:
            self.covered_frames += 1

        body, body_q = extract_canonical_body(img_b, wld_b, cnf_b)
        body_v = np.concatenate((body[0, :36] / np.sqrt(36.0), body[0, 36:] / np.sqrt(8.0)))

        m2d = img_b[0] * np.array([aspect, 1.0], dtype=np.float32)
        hips, sh = m2d[[23, 24]].mean(axis=0), m2d[[11, 12]].mean(axis=0)
        length = np.float32(np.linalg.norm(sh - hips))
        t_conf_arr = cnf_b[0, TORSO]
        t_conf = float(t_conf_arr.min()) if np.isfinite(t_conf_arr).all() else 0.0
        rel = covered and (t_conf >= 0.15) and bool(np.isfinite(length)) and (float(length) > EPS)
        if rel:
            self.visible_frames += 1
            self.torso_lengths.append(float(length))
        med = np.float32(float(np.median(self.torso_lengths))) if self.torso_lengths else np.float32(1.0)
        scale = np.log(np.maximum(length / med, EPS)) if np.isfinite(length) else 0.0
        root = np.append(np.concatenate((hips, sh)) / med, scale) / np.sqrt(5.0)

        raw_v = np.concatenate((body_v, np.nan_to_num(root))).astype(np.float32)
        raw_q = np.concatenate((body_q[0], np.full(5, t_conf * float(rel), dtype=np.float32)))
        ok = (raw_q >= 0.15) & np.isfinite(raw_v)
        self.last_pose = np.where(ok, raw_v, self.last_pose)
        self.has_pose |= ok
        return np.where(self.has_pose, self.last_pose, 0.0).astype(np.float32)

    def step(self, embedding: np.ndarray, image: np.ndarray, world: np.ndarray,
             confidence: np.ndarray, aspect: float, keep_raw: bool = True) -> dict:
        emb = np.asarray(embedding, dtype=np.float32)
        pose_v = self._causal_pose_frame(image, world, confidence, aspect)
        if keep_raw:
            self.raw_emb.append(emb.copy())
            self.raw_img.append(np.asarray(image, dtype=np.float32).copy())
            self.raw_world.append(np.asarray(world, dtype=np.float32).copy())
            self.raw_conf.append(np.asarray(confidence, dtype=np.float32).copy())

        self.win_raw_e.append(emb.copy())
        self.win_raw_p.append(pose_v.copy())
        t_now = self.t
        self.t += 1

        if t_now >= self.min_frames - 1 and (t_now % self.stride == 0):
            self._evaluate_window(t_now)
        return self._state_dict(t_now)

    def _state_dict(self, t_now: int) -> dict:
        return {
            "frame_index": t_now,
            "live_count": self.live_count,
            "stream": self.selected_stream,
            "clock": self.selected_clock,
            "coherence": round(self.coherence, 4),
            "coherence_raw": float(self.coherence),
            "confidence_tier": classify_count_confidence(self.coherence),
            "is_active": self.is_active,
            "energy_norm": round(self.energy_norm, 3),
            "pose_coverage": round(self.covered_frames / float(max(self.t, 1)), 3),
        }

    def _evaluate_window(self, t_now: int):
        w_start = max(0, t_now + 1 - self.max_win)
        if w_start > self.last_win_start and self.prev_update_t >= 0:
            if self.handoff_cycles > 0.0 and self.handoff_end_t >= self.handoff_w_start:
                span = max(self.handoff_end_t + 1 - self.handoff_w_start, 1)
                target_frac = 1.0 if w_start > self.handoff_end_t else float(np.clip((w_start - self.handoff_w_start) / float(span), 0.0, 1.0))
                delta = max(0.0, target_frac - self.handoff_banked_frac)
                self.acc_cycles_before_win += self.handoff_cycles * delta
                self.handoff_banked_frac = max(self.handoff_banked_frac, target_frac)
                if self.handoff_banked_frac >= 1.0 - 1e-12:
                    self.handoff_cycles = 0.0
            self.last_win_start = w_start

        raw_e = np.asarray(self.win_raw_e, dtype=np.float32)
        raw_p = np.asarray(self.win_raw_p, dtype=np.float32)
        sub_e = anchor_subspace(raw_e - raw_e.mean(axis=0, keepdims=True), rank=ANCHOR_RANK)
        mot_e = prepare_oscillation(dog_bandpass(sub_e, self.fps, self.base_cfg.slow_sigma_s), self.fps)
        mot_p = prepare_oscillation(dog_bandpass(raw_p, self.fps, self.base_cfg.slow_sigma_s), self.fps)

        cand_e, _ = select_stream_candidate(mot_e, self.fps, "embedder", self.base_cfg, samples=SAMPLES_ONLINE, clocks_grid=self.online_cfg.clocks_grid)
        cand_p, _ = select_stream_candidate(mot_p, self.fps, "pose", self.base_cfg, samples=SAMPLES_ONLINE, clocks_grid=self.online_cfg.clocks_grid)
        cov = self.covered_frames / float(max(self.t, 1))
        if self.mode == "embedder":
            chosen = cand_e
        elif self.mode == "pose":
            chosen = cand_p if cov >= POSE_COVERAGE_FLOOR else None
        else:
            chosen = choose_dual_candidate(cand_e, cand_p, cov)

        if chosen is not None:
            mot_sel = mot_p if chosen.stream == "pose" else mot_e
            thr = max(self.base_cfg.absolute_noise_floor, self.base_cfg.jitter_multiplier * mot_sel.jitter, EPS)
            ws = np.clip((mot_sel.envelope - thr) / thr, 0.0, 1.0)
            k = max(3, int(round(0.35 * self.fps)))
            r_arc = float(np.mean(np.maximum(mot_sel.steps[-k:] - mot_sel.jitter, 0.0)))
            o_arc = float(np.percentile(np.maximum(mot_sel.steps - mot_sel.jitter, 0.0), 75)) + EPS
            self.is_active = (float(np.mean(ws[-k:])) >= 0.35) and (r_arc >= 0.22 * o_arc)
            self.energy_norm = float(mot_sel.envelope[-1] / max(float(mot_sel.envelope.max()), EPS))
            self.selected_stream, self.selected_clock, self.coherence = chosen.stream, chosen.clock, chosen.score

            if chosen.score >= self.online_cfg.coherence_min:
                can_arm = (not self.online_cfg.pause_gate) or self.is_active
                if can_arm or (self.handoff_cycles > 0.0 and w_start == self.handoff_w_start):
                    self.handoff_w_start, self.handoff_end_t = w_start, t_now
                    self.handoff_cycles, self.handoff_banked_frac = chosen.cycles, 0.0
                if can_arm:
                    target = int(math.floor(self.acc_cycles_before_win + chosen.cycles + self.online_cfg.tick_offset))
                    if target > self.live_count:
                        self.live_count = target
        else:
            self.selected_stream, self.selected_clock, self.coherence = "none", 0.0, 0.0
            self.is_active, self.energy_norm = False, 0.0
        self.prev_update_t = t_now

    def flush_end_of_stream(self) -> dict:
        if self.t >= self.min_frames and self.prev_update_t != self.t - 1:
            self._evaluate_window(self.t - 1)
        return self._state_dict(max(self.t - 1, 0))

    def finalize_offline(self) -> ClipResult:
        if len(self.raw_emb) < 3:
            coverage = self.covered_frames / max(self.t, 1)
            return ClipResult(self.live_count, float(self.live_count), self.selected_stream,
                              self.selected_clock, self.coherence, coverage, None, None, None, 0.0, None, None)
        return count_offline_clip(
            np.asarray(self.raw_emb, dtype=np.float32), np.asarray(self.raw_img, dtype=np.float32),
            np.asarray(self.raw_world, dtype=np.float32), np.asarray(self.raw_conf, dtype=np.float32),
            self.aspect, self.fps, mode=self.mode, cfg=self.base_cfg,
        )
