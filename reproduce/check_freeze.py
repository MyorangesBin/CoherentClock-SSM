"""Rebuild freeze controls and the long failure case from the supplied video."""
import argparse
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coherentclock_app.cli import process_video_file


def save(path, frames, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, frames[0].shape[1::-1])
    try:
        if not writer.isOpened():
            raise RuntimeError("本机 OpenCV 不支持写入 FFV1")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    video = cv2.VideoCapture(str(path))
    try:
        for i, frame in enumerate(frames):
            ok, actual = video.read()
            if not ok or not np.array_equal(frame, actual):
                raise ValueError(f"{path.name} 第 {i} 帧与输入不一致")
        if video.read()[0] or video.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError("视频长度或帧率改变")
    finally:
        video.release()


def run(output):
    source = ROOT / "samples/sample_handstand_unseen.mp4"
    video = cv2.VideoCapture(str(source))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        video.release()
    if len(frames) != 295 or fps != 25:
        raise ValueError("请使用随附的 295 帧倒立行走视频")
    n = round(2 * fps)
    padded = [frames[0]] * n + frames + [frames[-1]] * n
    rng = np.random.default_rng(413)
    def noisy(frame):
        diff = rng.integers(-1, 2, size=frame.shape)
        return np.clip(frame.astype("int16") + diff, 0, 255).astype("uint8")

    jitter = [noisy(f) if i < n or i >= n + len(frames) else f for i, f in enumerate(padded)]
    clip = cv2.VideoCapture(str(ROOT / "samples/sample_squats_compound.mp4"))
    try:
        ok, base = clip.read()
        if not ok:
            raise ValueError("无法读入随附深蹲视频")
    finally:
        clip.release()
    phase = np.sin(2 * np.pi * np.arange(200) / 25)
    pan = [cv2.warpAffine(base, np.float32([[1, 0, 2*x], [0, 1, 0]]), base.shape[1::-1],
                          borderMode=cv2.BORDER_REFLECT_101) for x in phase]
    light = [cv2.add(base, (round(8*x),) * 3 + (0,)) for x in phase]
    print("工况 / 参考次数 / 输入策略 / 送入模型的帧数 / 在线结束 / 离线复算 / 在线档 / 离线档", flush=True)
    for name, reference, seq in (("stand", 12, frames), ("stand_pad2s", 12, padded),
                                 ("stand_noisy", 12, jitter), ("stand_twice", 24, frames * 2),
                                 ("squat_pan", 0, pan), ("squat_light", 0, light)):
        path = output / (name + ".avi")
        save(path, seq, fps)
        for raw in ([True, False] if seq is padded or reference == 0 else [False]):
            result = process_video_file(path, all_frames=raw)
            print(name, reference, result["input_policy"], result["counting_frames"],
                  result["online_eof_count"], result["offline_count"], result["online_eof_tier"],
                  result["confidence_tier"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="保留六个无损输入视频，指定新目录")
    args = parser.parse_args()
    try:
        if args.save:
            args.save.mkdir(parents=True, exist_ok=False)
            run(args.save)
        else:
            with tempfile.TemporaryDirectory() as temp:
                run(Path(temp))
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"复算中止，{error}\n")
