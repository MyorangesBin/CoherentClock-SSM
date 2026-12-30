import csv
import math
from statistics import median, mode
from pathlib import Path

import numpy as np


CONDITIONS = ("trim", "full", "splice", "warp", "compound")
LABELS = ("裁剪", "未裁", "拼接", "变速", "复合")
METHODS = ("wall", "proper", "uniform", "linear", "arc", "five", "appearance", "pose_ungated",
           "offline", "online_wall", "online_stride", "online")
CONTROL = ("product_offline", "product_online", "source_frames", "skipped_frames",
           "playback_offline", "playback_online")
SCORES = ("offline_score", "online_score", "pose_coverage")


def read_csv(name):
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if not headers or "" in headers or len(headers) != len(set(headers)):
            raise ValueError(f"{name} 表头缺失或重复")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{name} 行与表头的列数不符")
    return rows


def read_records():
    clips = read_csv("clips.csv")
    videos = [c["video"] for c in clips if c["split"] != "calibration"]
    seen = np.array([c["split"] == "seen" for c in clips if c["split"] != "calibration"])
    calibration, truth, repeats = [], [], []
    for c in clips:
        bounds = list(map(int, c["bounds_1based"].split()))
        if len(bounds) < 3 or bounds != sorted(set(bounds)) or not 1 <= bounds[0] < bounds[-1] <= int(c["frames"]):
            raise ValueError(f"{c['video']} 的周期边界错误")
        if c["split"] == "calibration":
            calibration.append(len(bounds) - 1)
        elif c["split"] in ("seen", "unseen"):
            truth.append(len(bounds) - 1)
            repeats.append(bounds[0] == 1 and bounds[-1] == int(c["frames"]))
        else:
            raise ValueError("未知的数据划分")
    if len({c["video"] for c in clips}) != 104 or (len(calibration), len(videos), seen.sum()) != (20, 84, 50):
        raise ValueError("校准、已见和未见动作应分别有 20、50、34 段原片")

    rows = read_csv("counts.csv")
    index = {(r["video"], r["condition"]): r for r in rows}
    if len(rows) != 420 or set(index) != {(v, c) for v in videos for c in CONDITIONS}:
        raise ValueError("每段评测原片应恰有 5 个不同的条件")
    data = {}
    for key in ("truth", *METHODS, *CONTROL, "repeat_of_trim", *SCORES):
        dtype = float if key in SCORES else int
        values = np.array([[index[v, c][key] for c in CONDITIONS] for v in videos], dtype=dtype)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{key} 含无效值")
        data[key] = values
    if not (data["truth"] == np.array(truth)[:, None]).all():
        raise ValueError("计数真值与周期边界不符")
    if (data["skipped_frames"] >= data["source_frames"]).any():
        raise ValueError("跳过的帧数应小于源帧数")
    for key in ("offline", "online"):
        if ((data["skipped_frames"] == 0) & (data[key] != data["playback_" + key])).any():
            raise ValueError("未跳帧时两种输入策略的结束读数应一致")
    if (data["pose_coverage"] > 1).any():
        raise ValueError("姿态覆盖率应在 0 到 1 之间")
    if not np.array_equal(data["offline"] == 0, data["offline_score"] == 0):
        raise ValueError("离线计数与无信号标记不符")
    if (data["online_stride"] > data["online"]).any():
        raise ValueError("在线结束读数低于末次常规读数")
    duplicate = np.zeros_like(data["truth"])
    duplicate[:, 1] = repeats
    if not np.array_equal(data["repeat_of_trim"], duplicate):
        raise ValueError("裁剪与全片的重复标记错误")
    for key in (*METHODS, *CONTROL, *SCORES):
        if not np.array_equal(data[key][repeats, 0], data[key][repeats, 1]):
            raise ValueError(f"同一输入的裁剪与全片记录不一致，字段 {key}")
    data["median"] = np.full_like(data["truth"], median(calibration))
    data["mode"] = np.full_like(data["truth"], mode(calibration))
    actions = np.array([v[2:].rsplit("_", 2)[0] for v in videos])
    calibrated = [c["video"][2:].rsplit("_", 2)[0] for c in clips if c["split"] == "calibration"]
    if not np.array_equal(np.isin(actions, calibrated), seen):
        raise ValueError("动作类别与已见、未见划分不符")
    return data, actions, seen


def signed_rank_p(diff):
    if not np.issubdtype(diff.dtype, np.integer):
        raise TypeError("请传入原片内累计的整数差")
    d = diff[diff != 0]
    if not len(d):
        return 1.0, 1.0
    a = abs(d)
    ranks = np.array([2 * sum(a < x) + sum(a == x) + 1 for x in a], int)
    signed = abs(int(np.sign(d) @ ranks))
    variance = int(ranks @ ranks)
    normal = math.erfc(max(0, signed - 2) / math.sqrt(2 * variance))
    ways = [1]
    for r in ranks.tolist():
        ways.extend([0] * r)
        for i in range(len(ways) - 1, r - 1, -1):
            ways[i] += ways[i - r]
    total = len(ways) - 1
    extreme = sum(n for i, n in enumerate(ways) if abs(2 * i - total) >= signed)
    assert sum(ways) == 2**len(d)
    return normal, extreme / 2**len(d)


def mcnemar_p(wins, losses):
    wins, losses = int(wins), int(losses)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_tests(d):
    wins = (d > 0).sum(axis=0)
    losses = (d < 0).sum(axis=0)
    raw = np.array([mcnemar_p(w, loss) for w, loss in zip(wins, losses)])
    order = np.argsort(raw)
    adjusted = np.empty(len(raw))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)))
    return wins, len(d) - wins - losses, losses, raw, adjusted


def resamples(n):
    return np.random.default_rng(2026).integers(0, n, (10_000, n))


def interval(change):
    ids = resamples(len(change))
    lo, hi = np.percentile(100 * change[ids].mean(axis=1), [2.5, 97.5])
    return f"{100 * change.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def tempo_effect(d):
    trim, _, splice, warp, compound = d.T
    return ((warp - trim) + (compound - splice)) / 2


def show_uniform(metric, uniform, offline, uniform_error):
    d = offline - uniform
    under = ((d > 0) & (uniform_error < 0)).sum(axis=0)
    print(f"{metric} 逐工况配对检验")
    print("工况    均匀  双时钟   胜   平   负    McNemar p      Holm p   胜例原少计/多计")
    rows = zip(LABELS, uniform.sum(axis=0), offline.sum(axis=0), *paired_tests(d), under)
    for label, a, b, win, tie, loss, p, q, low in rows:
        print(f"{label}    {a:4d}    {b:4d} {win:4d} {tie:4d} {loss:4d} {p:12.7g} {q:11.7g}       {low:2d}/{win-low:2d}")
    print("变速停顿对双时钟增益的平均影响", interval(tempo_effect(d)))


def auc(score, ok):
    pos, neg = score[ok], np.sort(score[~ok])
    if not len(pos) or not len(neg):
        raise ValueError("AUROC 需要同时有命中和未命中记录")
    ranks = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(ranks.mean() / (2 * len(neg)))


def risks(score, ok):
    _, group, counts = np.unique(-score.ravel(), return_inverse=True, return_counts=True)
    total = np.bincount(group, weights=(~ok).ravel())
    errors = np.repeat(total / counts, counts)
    n = np.arange(1, ok.size + 1)
    area = np.mean(np.cumsum(errors) / n)
    ideal = np.mean(np.maximum(n - ok.sum(), 0) / n)
    return f"AURC {area:.4f}，理想 AURC {ideal:.4f}，E-AURC {area - ideal:.4f}"


def main():
    data, actions, seen = read_records()
    truth = data["truth"]
    methods = ("median", "mode", *METHODS)
    hits = {m: (abs(data[m] - truth) <= 1).astype(int) for m in methods}
    exact = {m: (data[m] == truth).astype(int) for m in methods}
    print(f"校准集 20 段，中位数 {data['median'][0, 0]}，众数 {data['mode'][0, 0]}。评测集 84 段，各 5 种工况。")
    print("方法                  裁剪   未裁   拼接   变速   复合   总体   精确   已见   未见    MAE   命中  四项命中/精确")
    for m in methods:
        err, h = abs(data[m] - truth), hits[m]
        pct = [*h.mean(axis=0), h.mean(), exact[m].mean(), h[seen].mean(), h[~seen].mean()]
        worst = err[:, [0, 2, 3, 4]].max(axis=1)
        print(f"{m:18s}", *[f"{100*x:6.2f}" for x in pct], f"{err.mean():6.2f}  {h.sum():4d}",
              f"    {(worst <= 1).sum():2d}/{(worst == 0).sum():2d}")
    for m, ref in [("offline", "wall"), ("online", "online_wall"), ("offline", "arc"),
                   ("offline", "uniform"), ("offline", "linear"), ("offline", "five")]:
        d = hits[m] - hits[ref]
        print(f"\n{m} 相对 {ref}，命中率差以百分点计")
        print("仅前者命中", (d > 0).sum(), "仅后者命中", (d < 0).sum())
        for label, metric in [("OBO", hits), ("精确", exact)]:
            delta = metric[m] - metric[ref]
            p, permutation = signed_rank_p(delta.sum(axis=1))
            print(label, interval(delta.mean(axis=1)), f"近似 p={p:.8g}，精确置换 p={permutation:.8g}")
            if ref == "uniform":
                show_uniform(label, metric[ref], metric[m], data[ref] - truth)
        error = abs(data[m] - truth) - abs(data[ref] - truth)
        p, permutation = signed_rank_p(error.sum(axis=1))
        print(f"MAE {error.mean():+.2f} 次，近似 p={p:.8g}，精确置换 p={permutation:.8g}")
        if ref != "uniform":
            print("各条件 Holm 校正 p", dict(zip(LABELS, paired_tests(d)[-1].round(6).tolist())))
        native, perturbed = d[:, :2], d[:, 2:]
        gain = perturbed.mean(axis=1) - native.mean(axis=1)
        print("原速组净增", native.sum(), "扰动组净增", perturbed.sum(), "增益之差", interval(gain))
        leave_out = [100 * gain[actions != name].mean() for name in sorted(set(actions))]
        print(f"逐类剔除后的增益之差范围 [{min(leave_out):+.2f}, {max(leave_out):+.2f}]")
        if ref in ("wall", "online_wall", "uniform"):
            n = truth[:, 0]
            for label, mask in (("2–3 次", n <= 3), ("4–6 次", (n >= 4) & (n <= 6)), ("至少 7 次", n >= 7)):
                print(label, "原片", mask.sum(), "原速净增", native[mask].sum(),
                      "扰动净增", perturbed[mask].sum(), "总净增", d[mask].sum())
    for m in ("offline", "online"):
        score, ok = data[m+"_score"], hits[m].astype(bool)
        tier = (score > 0).astype(int) + (score >= .25).astype(int) + (score >= .40).astype(int)
        lo, hi = np.percentile([auc(score[i], ok[i]) for i in resamples(len(ok))], [2.5, 97.5])
        print(f"\n{m} 连续 AUROC {auc(score, ok):.4f} [{lo:.4f}, {hi:.4f}]，{risks(score, ok)}")
        print(f"{m} 四档 AUROC {auc(tier, ok):.4f}，{risks(tier, ok)}")
        coverage = data["pose_coverage"]
        print(f"{m} 姿态覆盖率 AUROC {auc(coverage, ok):.4f}，{risks(coverage, ok)}")
        use = score > 0
        print(f"剔除无候选后 AUROC {auc(score[use], ok[use]):.4f}")
        for i, label in enumerate(("无信号", "低", "中", "高")):
            mask = tier == i
            print(f"{label} 命中 {ok[mask].sum()}/{mask.sum()}，计数大于零 {(data[m][mask] > 0).sum()} 条")
    use = data["repeat_of_trim"] == 0
    print("去掉重复输入后的描述性检查")
    for m in ("wall", "uniform", "offline", "online_wall", "online"):
        print(m, f"{hits[m][use].sum()}/{use.sum()}")
    valid = data["offline_score"] > 0
    different = data["online"] != data["offline"]
    for group, mask in (("读数不一致", valid & different), ("读数一致", valid & ~different)):
        good = hits["online"] + hits["offline"]
        print(group, mask.sum(), "均命中、仅一方命中、均未命中", *(int((good[mask] == k).sum()) for k in (2, 1, 0)))
    change = hits["online"] - hits["online_stride"]
    print("末帧补算改变的读数", (data["online_stride"] != data["online"]).sum(),
          "新增命中", (change > 0).sum(), "减少命中", (change < 0).sum())


if __name__ == "__main__":
    try:
        main()
    except (OSError, csv.Error, KeyError, ValueError, TypeError, OverflowError) as error:
        raise SystemExit(f"无法复算，请检查输入表，{error}") from None
