"""按被试、种子配对统计，保留原实验的指标名称。"""
import csv
import math
import statistics as stats

from .config import save_json


def flatten(row):
    block = row["scores"]["top1"]
    values = {f"top1/retrieval/{name}": block["retrieval"][name]
              for name in ("top1", "top5", "cosine")}
    for rate, condition in block["conditions"].items():
        for kind, metrics in condition.items():
            for metric, value in metrics.items():
                values[f"top1/{rate}/{kind}_{metric}"] = value
    return values


def summarize(results, out):
    flat = {(r["subject"], r["seed"], r["group"]): flatten(r) for r in results}
    if not flat or len(flat) != len(results):
        raise ValueError("结果为空或包含重复实验")
    save_json(out / "summary.json", {"results": results})
    seeds = sorted({s for _, s, _ in flat})
    fields = ["subject", "metric", "G0", "G0_sd", "G3", "G3_sd", "delta", "ci_low", "ci_high"]
    with (out / "paired.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + [f"delta{s}" for s in seeds])
        writer.writeheader()
        for subject in sorted({p for p, _, _ in flat}):
            pairs = [s for s in seeds if all((subject, s, g) in flat for g in ("G0", "G3"))]
            if not pairs:
                continue
            for metric in flat[subject, pairs[0], "G0"]:
                base, improved = [[flat[subject, s, g][metric] for s in pairs] for g in ("G0", "G3")]
                diff = [b - a for a, b in zip(base, improved)]
                row = dict(subject=subject, metric=metric, G0=stats.mean(base),
                           G3=stats.mean(improved), delta=stats.mean(diff))
                row.update({f"delta{s}": v for s, v in zip(pairs, diff)})
                if len(diff) > 1:
                    row.update(G0_sd=stats.stdev(base), G3_sd=stats.stdev(improved))
                if len(diff) == 3:  # 原实验三种子、自由度 2 的双侧 95% t 区间
                    half = 4.30265273 * stats.stdev(diff) / math.sqrt(3)
                    row.update(ci_low=row["delta"] - half, ci_high=row["delta"] + half)
                writer.writerow(row)
