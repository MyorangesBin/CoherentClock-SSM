import argparse
from contextlib import contextmanager
import csv
import hashlib
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from coherentclock_app.core.signal_engine import OnlineCoherentClockCounter, count_offline_clip
from coherentclock_app.core.tracker import DualStreamTracker


def wall_count(embedding, fps):
    n = len(embedding)
    first, last = max(2, round(0.35 * fps)), min(round(8 * fps), n // 2 - 1)
    if first > last or np.all(embedding == embedding[0]):
        return 0
    x = embedding - embedding.mean(axis=0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    corr = np.array([np.einsum("ij,ij->i", x[:-k], x[k:]).mean()
                     for k in range(first - 1, last + 2)])
    peaks = np.flatnonzero((corr[1:-1] >= corr[:-2]) & (corr[1:-1] > corr[2:])) + 1
    if not len(peaks) or corr[peaks].max() <= 0:
        return 0
    peak = peaks[corr[peaks] >= 0.85 * corr[peaks].max()][0]
    return int(round((n - 1) / (first - 1 + peak)))


def compare(counter):
    stride = counter.live_count
    eof = counter.flush_end_of_stream()
    features = tuple(map(np.asarray, (counter.raw_emb, counter.raw_img, counter.raw_world, counter.raw_conf)))
    emb = features[0]
    online_wall = 0
    for end in range(counter.min_frames, len(emb) + 1):
        if (end - 1) % counter.stride == 0 or end == len(emb):
            online_wall = max(online_wall, wall_count(emb[max(0, end - counter.max_win):end], counter.fps))

    def estimate(*clocks):
        return count_offline_clip(*features, counter.aspect, counter.fps, clocks_grid=clocks).count

    result = counter.finalize_offline()
    return dict(wall=wall_count(emb, counter.fps), uniform=estimate(None), linear=estimate(0.), arc=estimate(1.),
                offline=result.count, online_wall=online_wall, online_stride=stride, online=eof["live_count"],
                offline_score=result.coherence, online_score=eof["coherence_raw"],
                stream=result.selected_stream, clock=result.selected_clock)


def analyze(frames, fps):
    counter = OnlineCoherentClockCounter(fps=fps)
    with DualStreamTracker() as tracker:
        for i, frame in enumerate(frames):
            obs = tracker.process_frame(frame, round(i * 1000 / fps))
            counter.step(obs.embedding, obs.image_landmarks, obs.world_landmarks, obs.visibility, obs.aspect)
    if not counter.t:
        raise ValueError("未读到可用视频帧")
    return dict(frames=counter.t, **compare(counter), pose_coverage=round(counter.covered_frames / counter.t, 4))


@contextmanager
def video(path):
    if not path.is_file():
        raise ValueError(f"找不到视频 {path.name}")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法读取视频或帧率 {path.name}")
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        def frames():
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    return
                yield frame

        yield fps, frames(), total
    finally:
        cap.release()


def original(path, info):
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"{path.name} 与索引中的原片不同")
    with video(path) as (fps, stream, _):
        frames = list(stream)
    total = int(info["frames"])
    repeat = list(map(int, info["repeat_frames_1based"].split()))
    if repeat and len(frames) == total - len(repeat):
        for pos in repeat:
            frames.insert(pos - 1, frames[pos - 2])
    if len(frames) != total or not math.isclose(fps, float(info["fps"])):
        raise ValueError(f"{path.name} 的帧数或帧率与索引不符")
    return frames, fps


def warp(trim, fps, video):
    seed = hashlib.sha256(f"{video}:camera".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    segments = np.array_split(np.arange(len(trim)), 4)
    for i, (segment, rate) in enumerate(zip(segments, (0.55, 1., 1.85, 0.8))):
        positions = np.rint(np.arange(0, len(segment) - 0.5, rate)).astype(int)
        if positions[-1] != len(segment) - 1:
            positions = np.append(positions, len(segment) - 1)
        for pos in segment[positions]:
            yield trim[pos]
        if i in (0, 2):
            end = trim[segment[-1]]
            for tick in range(round(2.5 * fps)):
                t = tick / fps
                dx = 2.5 * np.sin(2 * np.pi * 0.41 * t + 0.25)
                dy = 2.5 * np.sin(2 * np.pi * 0.27 * t + 1.15)
                shift = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
                frame = cv2.warpAffine(end, shift, end.shape[1::-1], borderMode=cv2.BORDER_REFLECT101)
                noise = rng.normal(0, 3.5, frame.shape).astype(np.float32)
                yield np.rint(np.clip(frame + noise, 0, 255)).astype(np.uint8)


def conditions(path):
    with Path(__file__).with_name("clips.csv").open(encoding="utf-8") as f:
        clips = {r["video"]: r for r in csv.DictReader(f)}
    if path.stem not in clips:
        raise ValueError("请按 clips.csv 的 video 列选择 UCF101 原片")
    item = clips[path.stem]
    frames, fps = original(path, item)
    donor = path.with_name("v_JumpRope_g06_c01.avi")
    if not donor.is_file():
        donor = path.parent.parent / "JumpRope" / donor.name
    idle, native_fps = original(donor, clips[donor.stem])
    offsets = np.rint(np.arange(round(26 * fps / native_fps)) * native_fps / fps).astype(int)
    lead, tail = ([cv2.resize(idle[start + min(i, 25)], frames[0].shape[1::-1]) for i in offsets]
                  for start in (304, 330))
    bounds = list(map(int, item["bounds_1based"].split()))
    trim = frames[bounds[0] - 1:bounds[-1]]
    warped = list(warp(trim, fps, path.stem))
    return fps, dict(trim=trim, full=frames, splice=lead + trim + tail, warp=warped, compound=lead + warped + tail)


def evaluate(path, ucf101):
    if ucf101:
        fps, variants = conditions(path)
        for label, frames in variants.items():
            yield label, analyze(frames, fps)
    else:
        with video(path) as (fps, stream, total):
            result = analyze(stream, fps)
        if math.isfinite(total) and result["frames"] < round(total):
            raise ValueError(f"{path.name} 未完整读入，实际读到 {result['frames']} 帧")
        yield path.name, result


def main():
    parser = argparse.ArgumentParser(description="在同一输入上比较等时表观、固定时钟与双时钟计数")
    parser.add_argument("video", type=Path, nargs="?", help="单段本地视频，省略时分析两段样例")
    parser.add_argument("--ucf101", action="store_true", help="从索引中的原始 AVI 重建五种工况")
    args = parser.parse_args()
    if args.ucf101 and args.video is None:
        parser.error("--ucf101 需要一个原始 AVI 文件")
    samples = ROOT / "samples"
    paths = [args.video] if args.video else [samples / f"sample_{k}.mp4" for k in ("squats_compound", "handstand_unseen")]
    try:
        for path in paths:
            for label, values in evaluate(path, args.ucf101):
                print(label, " ".join(f"{key}={value}" for key, value in values.items()), flush=True)
    except (OSError, ValueError, RuntimeError, csv.Error, KeyError, TypeError, IndexError, cv2.error) as error:
        parser.exit(1, f"对照失败，{error}\n")


if __name__ == "__main__":
    main()
