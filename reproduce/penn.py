import csv
import math
import sys
from pathlib import Path

import numpy as np


SYMMETRIC = {"squat", "pushup", "bench_press", "pullup", "situp", "jumping_jacks"}
MODELS = ("lite", "full", "heavy")


def paired_p(diff):
    diff = np.round(diff, 10)
    d = diff[diff != 0]
    if not len(d):
        return 1.0
    _, groups, sizes = np.unique(abs(d), return_inverse=True, return_counts=True)
    ranks = (sizes.cumsum() - (sizes - 1) / 2)[groups]
    z = max(0, abs(np.sign(d) @ ranks) - 1) / np.linalg.norm(ranks)
    return math.erfc(z / math.sqrt(2))


def read_records(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        rows = list(reader)
        names = reader.fieldnames or []
    expected = "model video action view frames direct_frames".split()
    for key in ("valid", "kept", "direct_valid", "direct_kept"):
        expected.extend([key, key + "_pck_pct", key + "_nme"])
        if key.startswith("direct"):
            expected.append(key + "_severe")
    expected.extend("angle_valid angle_valid_mae angle_kept angle_kept_mae asym_2d asym_3d rom_2d rom_3d".split())
    if sorted(names) != sorted(expected) or any(None in r or None in r.values() for r in rows):
        raise ValueError("Penn Action 字段缺失、重复或列数错误")
    videos = {r["video"] for r in rows}
    metadata = {tuple(r[k] for k in expected[1:6]) for r in rows}
    if len(rows) != 240 or len(videos) != 80 or len(metadata) != 80 or any(not v.isdigit() for v in videos):
        raise ValueError("每个模型应各有相同的 80 段视频")
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        if {r["video"] for r in group} != videos:
            raise ValueError(f"{model} 视频编号不全")
        d = {k: np.array([r[k] for r in group]) for k in expected[:4]}
        if not set(d["view"]) <= {"front", "back", "left", "right"} or "" in d["action"]:
            raise ValueError("视角或动作标签错误")
        for k in expected[4:]:
            d[k] = np.array([float(r[k]) if r[k] else np.nan for r in group])
        for k in ("frames", "direct_frames", "valid", "kept", "direct_valid", "direct_kept",
                  "direct_valid_severe", "direct_kept_severe", "angle_valid", "angle_kept"):
            if not np.isfinite(d[k]).all() or (d[k] < 0).any() or (d[k] % 1).any():
                raise ValueError(f"{k} 应为非负整数")
        if (d["direct_frames"] > d["frames"]).any() or (d["frames"] <= 0).any():
            raise ValueError("视频帧数或遮挡帧数错误")
        if (d["angle_kept"] > d["angle_valid"]).any() or (d["angle_valid"] > d["frames"]).any():
            raise ValueError("角度帧数错误")
        for key in ("valid", "kept"):
            if (d["direct_" + key] > d[key]).any() or (d["direct_" + key + "_severe"] > d["direct_" + key]).any():
                raise ValueError("直接遮挡帧数错误")
        if (d["direct_kept_severe"] > d["direct_valid_severe"]).any():
            raise ValueError("严重错检帧数错误")
        for key in ("asym", "rom"):
            a, b = d[key + "_2d"], d[key + "_3d"]
            if not np.array_equal(np.isnan(a), np.isnan(b)) or (np.minimum(a, b) < 0).any() or (np.maximum(a, b) > 180).any():
                raise ValueError(f"{key} 角度超出范围或不成对")
        yield model, d


def weighted(data, count, field):
    n, y = data[count], data[count + "_" + field]
    limit = {"pck_pct": 100, "mae": 180, "nme": np.inf}[field]
    if not n.sum() or not np.array_equal(n == 0, np.isnan(y)) or (y < 0).any() or (y > limit).any() or np.isinf(y).any():
        raise ValueError(f"{count} 与 {field} 不匹配")
    return np.average(y[n > 0], weights=n[n > 0])


def recompute(path):
    for model, d in read_records(path):
        print(f"\n{model.title()} 共 {d['frames'].sum():.0f} 帧，直接遮挡 {d['direct_frames'].sum():.0f} 帧")
        for title, prefix in (("全序列", ""), ("直接遮挡", "direct_")):
            keys = prefix + "valid", prefix + "kept"
            a, b = (d[k] for k in keys)
            if (b > a).any() or (a > d[prefix + "frames"]).any() or not 0 < b.sum() < a.sum():
                raise ValueError(f"{title} 帧数错误")
            n, m = a.sum(), b.sum()
            p, q = (weighted(d, k, "pck_pct") for k in keys)
            u, v = (weighted(d, k, "nme") for k in keys)
            before, after = (d[k + "_pck_pct"][b > 0] for k in keys)
            delta = after - before
            print(f"{title} 保留 {m:.0f}/{n:.0f} 帧 ({m/n:.1%})，有效视频 {sum(a > 0)} 段，保留 {len(delta)} 段")
            print(f"PCK (%) {p:.2f} → {q:.2f}，剔除帧 {(p*n-q*m)/(n-m):.2f}，NME {u:.4f} → {v:.4f}")
            print(f"按各视频保留帧数加权，筛选前 PCK {np.average(before, weights=b[b > 0]):.2f}%")
            print(f"视频配对 PCK 差中位数 {np.median(delta):+.2f} 个百分点，双侧 Wilcoxon 近似 p={paired_p(delta):.5g}")
        severe = d["direct_valid_severe"].sum()
        print(f"直接遮挡严重错检拦截 {severe-d['direct_kept_severe'].sum():.0f}/{severe:.0f} 帧")
        for label, key in (("有效", "angle_valid"), ("保留", "angle_kept")):
            print(f"角度{label} {d[key].sum():.0f} 帧，二维角 MAE {weighted(d, key, 'mae'):.2f}°")
        for label, group in (("全部", d["action"] != ""), ("对称动作", np.isin(d["action"], list(SYMMETRIC)))):
            ok = group & np.isfinite(d["asym_2d"])
            a, b = d["asym_2d"][ok], d["asym_3d"][ok]
            print(f"{label} {len(a)} 段，左右差 2D → 3D 均值（中位数）{a.mean():.2f}（{np.median(a):.2f}）"
                  f" → {b.mean():.2f}（{np.median(b):.2f}），均值变化 {(b-a).mean():+.2f}°，双侧近似 p={paired_p(b-a):.5g}")
        if model == "lite":
            error = d["direct_kept"] * np.nan_to_num(d["direct_kept_nme"])
            sample = d["video"] == "0944"
            print(f"0944 直接遮挡保留 {d['direct_kept'][sample].sum():.0f} 帧，占该子集保留帧 NME 总和的 {error[sample].sum()/error.sum():.1%}")
            view_gaps(d)


def view_gaps(d):
    front = np.isin(d["view"], ("front", "back"))
    rom = np.column_stack((d["rom_2d"], d["rom_3d"]))
    comparisons = []
    groups = {action: d["action"] == action for action in sorted(set(d["action"]))}
    groups["深蹲剔除 1689"] = (d["action"] == "squat") & (d["video"] != "1689")
    for action, subset in groups.items():
        ok = subset & np.isfinite(rom).all(axis=1)
        a, b = rom[front & ok], rom[~front & ok]
        if len(a) and len(b):
            x, y = abs(a.mean(axis=0) - b.mean(axis=0))
            print(f"{action} 正背/侧 {len(a)}/{len(b)} 段，ROM 组间差 2D {x:.2f}°，3D {y:.2f}°")
            if action != "深蹲剔除 1689":
                comparisons.append(y < x)
    print(f"3D 组间差缩小 {sum(comparisons)}/{len(comparisons)} 类")


if __name__ == "__main__":
    try:
        recompute(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("penn.csv"))
    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(f"无法复算 Penn Action，请检查输入表，{error}") from None
