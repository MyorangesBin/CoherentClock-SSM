"""Analyze local videos and export counts, posture measurements and annotated frames."""
import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unicodedata

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
LAB_DIR = APP_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from coherentclock_app.core.posture_engine import PostureAssessmentEngine
from coherentclock_app.core.renderer import render_annotated_frame
from coherentclock_app.core.signal_engine import (
    OnlineCoherentClockCounter,
    classify_count_confidence,
)
from coherentclock_app.core.session import FrameStream
from coherentclock_app.core.tracker import DualStreamTracker

TELEMETRY_CSV_COLUMNS = (
    "frame_index", "time_s", "live_count", "stream", "clock", "coherence",
    "confidence_tier", "is_active", "energy_norm", "pose_reliable",
    "bone_distortion", "bilateral_asym_deg", "torso_tilt_deg", "rom_deg", "posture_status",
)


def _csv_float(val, digits: int = 3) -> str:
    if val is None:
        return ""
    fv = float(val)
    return f"{fv:.{digits}f}" if math.isfinite(fv) else ""


def make_telemetry_row(frame_index: int, elapsed_s: float, state: dict, psnap, *, final=False) -> dict:
    raw_coh = state.get("coherence_raw", state.get("coherence", 0.0))
    return {
        "frame_index": int(frame_index),
        "time_s": _csv_float(elapsed_s, 3),
        "live_count": int(state.get("live_count", 0)),
        "stream": str(state.get("stream", "none")),
        "clock": _csv_float(state.get("clock", 0.0), 2),
        "coherence": _csv_float(raw_coh, 6),
        "confidence_tier": str(state.get("confidence_tier", classify_count_confidence(raw_coh))),
        "is_active": int(bool(state.get("is_active", False))),
        "energy_norm": _csv_float(state.get("energy_norm", 0.0), 4 if final else 3),
        "pose_reliable": int(bool(psnap.pose_reliable)),
        "bone_distortion": _csv_float(psnap.bone_distortion, 4),
        "bilateral_asym_deg": _csv_float(psnap.bilateral_asym_deg, 2),
        "torso_tilt_deg": _csv_float(psnap.torso_tilt_deg, 2),
        "rom_deg": _csv_float(psnap.rom_deg, 1),
        "posture_status": str(psnap.status_level),
    }


def build_telemetry_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(TELEMETRY_CSV_COLUMNS), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def same_path(a: Path, b: Path) -> bool:
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _path_key(path: Path):
    if sys.platform in ("darwin", "win32"):
        return Path(unicodedata.normalize("NFC", str(path)).casefold())
    return path


@contextmanager
def _staged_outputs(*paths: Path | None, source: Path | None = None):
    """Prepare all outputs before publishing any file, and roll back failed replacements."""
    targets = [p.resolve() if p is not None else None for p in paths]
    files = [p for p in targets if p is not None]
    for i, p in enumerate(files):
        if source is not None and (p == source or same_path(p, source)):
            raise ValueError(f"Output path cannot overwrite input video: {p}")
        if p.exists() and not p.is_file():
            raise ValueError(f"Output must be a regular file: {p}")
        for q in files[:i]:
            a, b = _path_key(p), _path_key(q)
            if a == b or a in b.parents or b in a.parents or same_path(p, q):
                raise ValueError("Output paths must be distinct files.")

    with ExitStack() as scratch:
        staged = {}
        for dest in files:
            dest.parent.mkdir(parents=True, exist_ok=True)
            folder = scratch.enter_context(tempfile.TemporaryDirectory(prefix=".cc_", dir=dest.parent))
            staged[dest] = Path(folder) / ("result" + dest.suffix)
        yield tuple(staged.get(p) for p in targets)
        with ExitStack() as rollback:
            for dest, temp in staged.items():
                old = None
                if len(files) > 1 and dest.exists():
                    old = temp.with_name("previous")
                    try:
                        os.link(dest, old)
                    except OSError:
                        shutil.copy2(dest, old)
                os.replace(temp, dest)
                if old is not None:
                    rollback.callback(os.replace, old, dest)
                elif len(files) > 1:
                    rollback.callback(dest.unlink, missing_ok=True)
            rollback.pop_all()


def atomic_write_text(dest: Path, text: str):
    with _staged_outputs(dest) as (tmp,):
        tmp.write_text(text, encoding="utf-8", newline="")


def declared_frames(cap) -> int:
    value = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return int(round(value)) if value and math.isfinite(value) and value > 0 else 0


class Mp4Writer:
    def __init__(self, path: Path, fps: float):
        self.path, self.fps = path, fps
        self.writer = self.shape = None
        self.count = 0

    def append(self, frame):
        h, w = frame.shape[:2]
        if self.writer is None:
            if self.count:
                raise RuntimeError("Recording closed. Save the current recording first.")
            self.shape = (h, w)
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                          (w + w % 2, h + h % 2))
            if not self.writer.isOpened():
                self.close()
                raise RuntimeError("Cannot open MP4 writer")
        if (h, w) != self.shape:
            raise ValueError(f"Frame size changed at frame {self.count}")
        if h % 2 or w % 2:
            frame = cv2.copyMakeBorder(frame, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
        self.writer.write(frame)
        self.count += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def save(self, dest: Path):
        self.close()
        with _staged_outputs(dest) as (tmp,):
            shutil.copyfile(self.path, tmp)
            _verify_mp4(tmp, self.count)


def _verify_mp4(path, count):
    if not count:
        raise ValueError("No frames to export")
    cap = cv2.VideoCapture(str(path))
    decoded = 0
    try:
        while cap.isOpened() and cap.read()[0]:
            decoded += 1
    finally:
        cap.release()
    if decoded != count:
        raise RuntimeError(f"Encoded MP4 frame count mismatch: decoded {decoded}/{count}")


@contextmanager
def _video_output(dest: Path | None, fps: float):
    if dest is None:
        yield None
        return
    video = Mp4Writer(dest, fps)
    try:
        yield video.append
    finally:
        video.close()
    _verify_mp4(dest, video.count)


def process_video_file(
    video_path: Path, *, mode: str = "dual",
    out_video: Path | None = None, out_json: Path | None = None, out_csv: Path | None = None,
    caution_asym_deg: float = 12.0, alert_asym_deg: float = 22.0,
    bone_dev_limit_pct: float = 35.0, bone_guard_enabled: bool = True, all_frames: bool = False,
) -> dict:
    video_path = Path(video_path)
    if mode not in ("dual", "embedder", "pose"):
        raise ValueError(f"Invalid mode {mode!r}; expected 'dual', 'embedder', or 'pose'.")
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    source = video_path.resolve()
    options = dict(bone_dev_limit=round(bone_dev_limit_pct / 100.0, 4), bone_guard_enabled=bone_guard_enabled,
                   caution_asym_deg=caution_asym_deg, alert_asym_deg=alert_asym_deg)
    with _staged_outputs(out_video, out_json, out_csv, source=source) as paths:
        return _analyze_video(source, mode, options, all_frames, *paths)


def _analyze_video(video_path, mode, posture_options, all_frames, out_video, out_json, out_csv):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not 1 <= fps <= 1000:
            raise ValueError(f"Invalid FPS in video (expected 1 to 1000): {video_path}")
        expected = declared_frames(cap)
        counter = OnlineCoherentClockCounter(fps=fps, mode=mode)
        posture = PostureAssessmentEngine(fps=fps, **posture_options)
        hip_trail, energy_hist = deque(maxlen=42), deque(maxlen=140)
        telemetry_rows = []
        with _video_output(out_video, fps) as append:
            with DualStreamTracker() as tracker:
                stream = FrameStream(tracker, counter, posture, all_frames=all_frames)
                while True:
                    t = stream.frames
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    obs, st, psnap = stream.push(frame)
                    if out_csv is not None:
                        telemetry_rows.append(make_telemetry_row(t, t / fps, st, psnap))
                    if append is not None:
                        hip = obs.image_landmarks[[23, 24]]
                        hip_trail.append(tuple(map(float, hip.mean(axis=0))) if np.isfinite(hip).all() else None)
                        energy_hist.append(st["energy_norm"])
                        last = (frame, obs.image_landmarks, obs.world_landmarks, obs.posture_confidence)
                        append(render_annotated_frame(*last, st, psnap, hip_trail, energy_hist, t / fps))

                stream.drain()
            if stream.frames == 0:
                raise ValueError(f"Video contains 0 readable frames: {video_path}")
            if stream.frames < expected:
                raise ValueError(f"Incomplete input: decoded {stream.frames}/{expected} frames from {video_path}")
            live_stride = int(stream.state["live_count"])
            eof_state = stream.finish()
            offline = counter.finalize_offline()
            if append is not None:
                energy_hist[-1] = eof_state["energy_norm"]
                eof_state["repeat_overlay"] = st.get("repeat_overlay", False)
                final = render_annotated_frame(*last, eof_state, psnap, hip_trail, energy_hist,
                                               (stream.frames - 1) / fps, offline_count=offline.count)
                for _ in range(max(1, int(round(fps)))):
                    append(final)
    finally:
        cap.release()

    result = {
        "video": video_path.name,
        **stream.summary(),
        "online_eof_tier": eof_state["confidence_tier"],
        "fps": round(fps, 3),
        "mode": mode,
        "settings": {
            "caution_asym_deg": posture.caution_asym_deg,
            "alert_asym_deg": posture.alert_asym_deg,
            "bone_dev_limit_pct": round(posture.bone_dev_limit * 100, 2),
            "bone_guard_enabled": posture.bone_guard_enabled,
        },
        "online_live_count": live_stride,
        "online_eof_count": int(eof_state["live_count"]),
        "offline_count": int(offline.count),
        "offline_cycles_continuous": round(float(offline.cycles_continuous), 3),
        "selected_stream": offline.selected_stream,
        "selected_clock": offline.selected_clock,
        "coherence": round(float(offline.coherence), 4),
        "coherence_raw": float(offline.coherence),
        "confidence_tier": offline.confidence_tier,
        "pose_coverage": round(float(offline.pose_coverage), 4),
        "cpu_infer_p50_ms": round(float(np.median(stream.infer_times)), 2),
        "posture_summary": posture.summary(),
    }

    if out_json is not None:
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if out_csv is not None:
        telemetry_rows[-1] = make_telemetry_row(stream.frames - 1, (stream.frames - 1) / fps, eof_state, psnap, final=True)
        out_csv.write_text(build_telemetry_csv(telemetry_rows), encoding="utf-8", newline="")
    return result


def main():
    parser = argparse.ArgumentParser(description="CoherentClock-SSM Headless Video Analyzer (Offline K=2 + Causal Online K=3)")
    parser.add_argument("video", type=Path, help="Input exercise video path")
    parser.add_argument("--mode", choices=("dual", "embedder", "pose"), default="dual")
    parser.add_argument("--out-video", type=Path, default=None, help="Optional annotated MP4 output path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional 15-column CSV telemetry path")
    parser.add_argument("--caution-deg", type=float, default=12.0)
    parser.add_argument("--alert-deg", type=float, default=22.0)
    parser.add_argument("--bone-limit-pct", type=float, default=35.0)
    parser.add_argument("--no-bone-guard", action="store_true")
    parser.add_argument("--all-frames", action="store_true", help="Run the original frame-by-frame evaluation without still-frame detection")
    args = parser.parse_args()
    try:
        res = process_video_file(
            args.video, mode=args.mode, out_video=args.out_video, out_json=args.out_json, out_csv=args.out_csv,
            caution_asym_deg=args.caution_deg, alert_asym_deg=args.alert_deg,
            bone_dev_limit_pct=args.bone_limit_pct, bone_guard_enabled=not args.no_bone_guard, all_frames=args.all_frames,
        )
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
