"""Recompute paired input, sampling, online-counter and pose-model comparisons."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recompute import CONDITIONS, LABELS, interval, mcnemar_p, paired_tests, read_csv, read_records


def load_matrix(name, videos, conditions, methods):
    rows = read_csv(name)
    index = {(r["video"], r["condition"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {(v, c) for v in videos for c in conditions}:
        raise ValueError(f"{name} 每段原片应恰有 {len(conditions)} 种工况")
    data = {}
    for key in methods:
        dtype = float if key == "coverage" else int
        x = np.array([[index[v, c][key] for c in conditions] for v in videos], dtype=dtype)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"{key} 数值无效")
        data[key] = x
    return data


def stress(videos, main):
    conditions = "outdoor indoor sway slowdown warmup sinusoid dark drop occlusion mirror".split()
    methods = "wall uniform linear arc dual image pose uniform_visibility dual_visibility".split()
    d = load_matrix("stress.csv", videos, conditions, methods + ["truth", "frames", "coverage"])
    y = main["truth"][:, :1]
    if not (d["truth"] == y).all() or (d["frames"] < 1).any() or (d["coverage"] > 1).any():
        raise ValueError("附加条件的真值、帧数或覆盖率有误")
    print("主实验计数权重由可见度改为乘积，列出改变数、改后 OBO 命中数")
    for key in ("offline", "online"):
        other = main["product_" + key]
        print(key, (other != main[key]).sum(), (abs(other - y) <= 1).sum())
    print("裁剪段离线读数改变", (main["product_offline"][:, 0] != main["offline"][:, 0]).sum())
    err = {k: abs(d[k] - y) for k in methods}
    print("附加扰动，每项 84 段。各列为误差不超过一次的命中数")
    print("工况         ", " ".join(methods))
    for i, name in enumerate(conditions):
        print(f"{name:12s}", *(int((err[k][:, i] <= 1).sum()) for k in methods))
    print("\n六种时序扰动的 OBO、精确命中数、六项都满足 OBO 的原片数")
    for key in ("uniform", "arc", "dual"):
        e = err[key][:, :6]
        print(key, (e <= 1).sum(), (e == 0).sum(), (e.max(axis=1) <= 1).sum())
    print("双时钟相对均匀采样，转为 OBO 命中的原片中，原先少计、原先多计")
    for j, name in enumerate(conditions[:6]):
        win = (err["dual"][:, j] <= 1) & (err["uniform"][:, j] > 1)
        delta = (d["uniform"][:, j] - y[:, 0])[win]
        print(name, (delta < 0).sum(), (delta > 0).sum())
    for ref, target in (("uniform", "dual"), ("uniform_visibility", "dual_visibility"), ("wall", "dual")):
        print(f"\n{target} 相对 {ref}，列出仅前者命中 / 仅后者命中、校正 p 和各方法 MAE")
        for limit in (1, 0):
            print("OBO" if limit else "精确")
            diff = (err[target] <= limit).astype(int) - (err[ref] <= limit)
            groups = ((0, 3), (3, 6)) if ref == "wall" else ((0, 6),)
            for first, last in (*groups, (6, 10)):
                wins, _, losses, _, adjusted = paired_tests(diff[:, first:last])
                for j, (w, loss, p) in enumerate(zip(wins, losses, adjusted), first):
                    print(f"{conditions[j]:12s} {w:2d}/{loss:<2d} {p:10.5g}   "
                          f"{err[ref][:, j].mean():.2f} → {err[target][:, j].mean():.2f}")
    print("\n视觉扰动相对裁剪段，命中状态一致率、整数一致率、平均躯干覆盖率")
    clean = main["product_offline"][:, :1]
    agree = ((err["dual"] <= 1) == (abs(clean-y) <= 1)).mean(axis=0)
    for i in range(6, 10):
        same = (d["dual"][:, i] == clean[:, 0]).mean()
        print(f"{conditions[i]:12s} {agree[i]:.1%} {same:.1%} {d['coverage'][:, i].mean():.1%}")


def playback(d):
    frames, skipped = d["source_frames"], d["skipped_frames"]
    print(f"\n主实验视频经无损编码重放。源帧 {frames.sum()}，默认跳过 {skipped.sum()} 帧")
    print("各工况含跳帧的记录数", (skipped > 0).sum(axis=0).tolist())
    for name in ("offline", "online"):
        raw, guard = d[name], d["playback_" + name]
        a, b = abs(raw - d["truth"]), abs(guard - d["truth"])
        print(f"{name} 逐帧 → 默认，列出读数改变数、OBO、精确命中、MAE")
        for j, label in enumerate((*LABELS, "总体")):
            column = j if j < len(LABELS) else slice(None)
            x, y = a[:, column], b[:, column]
            changes = (raw[:, column] != guard[:, column]).sum()
            print(f"{label} {changes:3d}    {(x <= 1).sum():3d} → {(y <= 1).sum():3d}   "
                  f"{(x == 0).sum():3d} → {(y == 0).sum():3d}   {x.mean():.2f} → {y.mean():.2f}")
        diff = (b <= 1).astype(int) - (a <= 1)
        print("OBO 差与按原片重采样的 95% 区间（百分点）", interval(diff.mean(axis=1)))


def online(videos, d):
    methods = ("ema", "dog", "handoff", "k2", "k3", "k5")
    fields = ["truth", "pauses", "first_reading", *methods, *("late_" + m for m in methods)]
    a = load_matrix("online.csv", videos, CONDITIONS, fields)
    if not np.array_equal(a["truth"], d["truth"]) or not np.array_equal(a["k3"], d["online"]):
        raise ValueError("在线消融的真值或三点计数与主表不符")
    if (a["pauses"] != [0, 0, 0, 2, 2]).any():
        raise ValueError("变速和复合工况每段应有两次停顿")
    first = a["first_reading"]
    if (first > a["k3"]).any() or not np.array_equal(first > 0, a["k3"] > 0):
        raise ValueError("首次增计与三点法的在线结束值不符")
    print("\n表 3，各工况与总体 OBO（%）、MAE、变速和复合误触率（%）")
    for m in ("online_wall", *methods):
        counts = d[m] if m == "online_wall" else a[m]
        error = abs(counts - d["truth"])
        hits = error <= 1
        obo = " ".join(f"{100*h:.2f}" for h in hits.mean(axis=0))
        late = "—"
        if m != "online_wall":
            bad = a["late_" + m]
            if (bad > a["pauses"]).any():
                raise ValueError(f"{m} 误触数超过停顿次数")
            rates = bad[:, 3:].sum(axis=0) / a["pauses"][:, 3:].sum(axis=0)
            late = " / ".join(f"{100*x:.1f}" for x in rates)
        print(f"{m:11s} {obo} {100*hits.mean():.2f}  {error.mean():.2f}  {late}")
    print(f"在线结束值为正的 {np.count_nonzero(first)} 条记录中，有 {np.count_nonzero(first > 1)} 条从零直接跳到 2 或更高。")


def backbones(videos, d):
    models = ("lite", "full", "heavy")
    rows = read_csv("backbones.csv")
    by_clip = {(r["video"], r["model"]): r for r in rows}
    if len(rows) != len(by_clip) or set(by_clip) != {(v, m) for v in videos for m in models}:
        raise ValueError("每段裁剪视频应对应三种姿态模型")
    truth, frames = d["truth"][:, 0], d["source_frames"][:, 0]
    timed = np.array([bool(by_clip[v, "lite"]["pair_ms"]) for v in videos])
    if timed.sum() != 8 or frames[timed].sum() != 963:
        raise ValueError("测速应为 8 段共 963 帧")
    ref = abs(d["offline"][:, 0] - truth) <= 1
    print("\n表 A7，帧率、姿态覆盖率、仅姿态 OBO、双流 OBO、双流 MAE、相对 Lite 胜/负及配对 p")
    for m in models:
        group = [by_clip[v, m] for v in videos]
        cov = np.array([float(r["coverage"]) for r in group])
        pose, dual = (np.array([int(r[k]) for r in group]) for k in ("pose", "dual"))
        if not np.array_equal([bool(r["pair_ms"]) for r in group], timed):
            raise ValueError("三种模型使用的测速片段不同")
        ms = np.array([float(r["pair_ms"]) for r in group if r["pair_ms"]])
        if not ((0 <= cov) & (cov <= 1) & (pose >= 0) & (dual >= 0)).all():
            raise ValueError("模型覆盖率或计数无效")
        if not np.isfinite(ms).all() or (ms <= 0).any():
            raise ValueError("测速记录不完整或不一致")
        baseline = ((pose, "pose_ungated"), (dual, "offline"), (cov, "pose_coverage"))
        if m == "lite" and any(not np.array_equal(x, d[k][:, 0]) for x, k in baseline):
            raise ValueError("Lite 结果与主表不符")
        fps = 1000 / np.average(ms, weights=frames[timed])
        error = abs(dual - truth)
        hit = error <= 1
        w, loss = (hit & ~ref).sum(), (ref & ~hit).sum()
        test = "—" if m == "lite" else f"{w}/{loss}  {mcnemar_p(w, loss):.3f}"
        pose_hit = (abs(pose - truth) <= 1).mean()
        print(f"{m:5s} {fps:5.1f} {cov.mean():.1%} {pose_hit:.2%} "
              f"{hit.mean():.2%} {error.mean():.2f}  {test}")


def freeze(clips):
    gt = {c["video"]: len(c["bounds_1based"].split()) - 1 for c in clips if c["split"] == "calibration"}
    static = ("horizontal", "exposure", "mixture")
    sources = ("crop", "padded", *static, "speed_and_pauses", "half_speed",
               "mp4_horizontal", "mp4_exposure", "mp4_mixture", "mp4_crop", "mp4_pan_intro")
    modes = ("all_frames", "freeze_guard")
    rows = read_csv("freeze.csv")
    index = {(r["video"], r["source"], r["input_policy"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {(v, s, m) for v in gt for s in sources for m in modes}:
        raise ValueError("校准对照缺失或重复")
    for (v, s, m), r in index.items():
        n, k = int(r["frames"]), int(r["counting_frames"])
        still = s.removeprefix("mp4_") in static
        if int(r["truth"]) != (0 if still else gt[v]) or not 1 <= k <= n or (m == modes[0] and k != n):
            raise ValueError("校准对照真值或帧数有误")
        if (still and n != 200) or n != int(index[v, s, modes[0]]["frames"]):
            raise ValueError("两种输入策略应读取相同的源帧")
        for key in ("online", "offline"):
            if int(r[key]) < 0 or r[key+"_tier"] not in ("no_signal", "low", "moderate", "high"):
                raise ValueError("校准计数或分档有误")
        if (int(r["offline"]) == 0) != (r["offline_tier"] == "no_signal"):
            raise ValueError("离线计数和无信号标记不符")
    print("\n校准对照，各项 20 段，依次为在线结束、整段复算")
    pairs = {"padded": "crop", "mp4_pan_intro": "mp4_crop"}
    for mode in modes:
        for source in sources:
            if source.removeprefix("mp4_") in static:
                ref, label = None, "非零误报"
            elif source in pairs:
                ref, label = (pairs[source], mode), "较同编码裁剪改变"
            elif mode == modes[1]:
                ref, label = (source, modes[0]), "较逐帧改变"
            else:
                continue
            delta = []
            for key in ("online", "offline"):
                delta.append(sum(int(index[v, source, mode][key]) !=
                                 (int(index[v, ref[0], ref[1]][key]) if ref else 0) for v in gt))
            print(f"{mode:13s} {source:17s} {label}", *delta)


if __name__ == "__main__":
    try:
        data, _, _ = read_records()
        clips = read_csv("clips.csv")
        videos = [r["video"] for r in clips if r["split"] != "calibration"]
        playback(data)
        stress(videos, data)
        freeze(clips)
        online(videos, data)
        backbones(videos, data)
    except (OSError, csv.Error, KeyError, ValueError, TypeError, OverflowError) as error:
        raise SystemExit(f"无法复算补充对照，请检查输入表，{error}") from None
