"""控制总时长和总圈数，检查快慢次序与真实停顿对在线计数的影响。"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coherentclock_app.core import signal_engine as engine


def measure(parts):
    phase, start = [], 0
    for seconds, turns in parts:
        phase.extend(np.linspace(start, start + turns, seconds * 25, endpoint=False))
        start += turns
    radians = 2 * np.pi * np.asarray(phase)
    clips = np.zeros((len(phase), 1024), np.float32)
    clips[:, 0], clips[:, 1] = np.cos(radians), np.sin(radians)
    missing = (np.full((33, 2), np.nan), np.full((33, 3), np.nan), np.zeros(33), 1.0)
    online = engine.OnlineCoherentClockCounter(25, mode="embedder")
    control = engine.OnlineCoherentClockCounter(25, mode="embedder", online_cfg=engine.OnlineConfig(pause_gate=False))
    for frame in clips:
        online.step(frame, *missing)
        control.step(frame, *missing, keep_raw=False)
    end = online.flush_end_of_stream()
    free = control.flush_end_of_stream()
    projected = engine.anchor_subspace(clips - clips.mean(axis=0, keepdims=True))
    signal = engine.dog_bandpass(projected, 25, online.base_cfg.slow_sigma_s)
    motion = engine.prepare_oscillation(signal, 25)
    peak, _ = engine.select_stream_candidate(motion, 25, "embedder", online.base_cfg,
                                             engine.SAMPLES_ONLINE, online.online_cfg.clocks_grid)
    steps = np.maximum(motion.steps - motion.jitter, 0)
    cutoff = 0.22 * (np.percentile(steps, 75) + engine.EPS)
    return (end["live_count"], free["live_count"], online.finalize_offline().count,
            f"{peak.cycles:.2f}", f"{steps[-9:].mean():.3f}", f"{cutoff:.3f}", end["is_active"])


if __name__ == "__main__":
    fast, slow, rest = (6, 6), (14, 2), (12, 0)
    cases = {"先快后慢": [fast, slow], "先慢后快": [slow, fast], "全程匀速": [(20, 8)],
             "开始前停": [rest, (8, 8)], "中途停顿": [(4, 4), rest, (4, 4)], "结束后停": [(8, 8), rest]}
    print("20 秒 8 圈，每秒 25 帧。各列为在线、关闭暂停判断、离线、末窗圈数、末九帧平均有效步长、门限、末次判定为活动。")
    for name, parts in cases.items():
        print(name, *measure(parts))
