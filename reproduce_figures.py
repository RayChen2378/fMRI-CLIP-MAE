"""用仓库内的结果表和存档样例重绘报告关键图，无需模型或 NSD 分片。"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from visualize import retrieval_chart

ROOT = Path(__file__).resolve().parent / "results"
INK, MUTED, GRID = "#183550", "#49637a", "#dae4eb"
BLUE, GREEN, RED = "#355c85", "#05776c", "#b24e2f"


def rows(name):
    with (ROOT / "tables" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def font(size):
    return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=18, color=INK, anchor="lm"):
    draw.text((x, y), str(value), font=font(size), fill=color, anchor=anchor)


def canvas(title, subtitle, height, width=1344):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 10, 92), fill=GREEN)
    text(draw, 32, 30, title, 30)
    text(draw, 32, 70, subtitle, 19, MUTED)
    return image, draw


def lines(draw, left, title, labels, series, ticks, digits, highlight=None, connect=True):
    x = lambda i: left + 72 + 530 * i / (len(labels) - 1)
    y = lambda v: 422 - 242 * (v - ticks[0]) / (ticks[-1] - ticks[0])
    text(draw, left + 14, 124, title, 21)
    for tick in ticks:
        draw.line((x(0), y(tick), x(len(labels) - 1), y(tick)), fill=GRID, width=1)
        text(draw, left + 56, y(tick), f"{tick:.{digits}f}", 16, MUTED, "rm")
    for i, label in enumerate(labels):
        if len(labels) <= 10 or i == 0 or label % 5 == 0:
            text(draw, x(i), 450, label, 17, MUTED, "mm")
    if highlight is not None:
        xx = x(labels.index(highlight))
        draw.line((xx, 166, xx, 424), fill="#c59538", width=2)
    for index, (name, values) in enumerate(series):
        if len(values) != len(labels) or not all(ticks[0] <= v <= ticks[-1] for v in values):
            raise ValueError(f"{name} 的数据长度或坐标范围与 {title} 不符")
        color = (BLUE, GREEN)[index]
        text(draw, left + 430 + 90 * index, 124, name, 19, color)
        points = [(x(i), y(v)) for i, v in enumerate(values)]
        if connect:
            draw.line(points, fill=color, width=3)
        for px, py in points:
            if index == 0:
                draw.rectangle((px-6, py-6, px+6, py+6), fill="white", outline=color, width=3)
            else:
                draw.ellipse((px-4, py-4, px+4, py+4), fill=color)


def history(out):
    data = rows("baseline")
    image, draw = canvas("Single-task and joint models", "subj01  /  test split  /  "
                         "x = random seed  /  75% completion mask  /  one point per run", 486)
    for j, (metric, single, title, ticks) in enumerate([
        ("top1", "clip", "Top-1 (%)", [20, 21, 22, 23, 24]),
        ("psnr75", "mae", "Masked PSNR (dB)", [18.90, 18.93, 18.96, 18.99, 19.02])
    ]):
        series = [(model.upper(), [float(r[metric]) * (100 if j == 0 else 1)
                                   for r in sorted(data, key=lambda r: r["seed"]) if r["model"] == model])
                  for model in (single, "joint")]
        lines(draw, 24 + j * 660, title, [42, 43, 44], series, ticks, 2 if j else 0, connect=False)
    image.save(out / "baseline.png")

    data = rows("v2_loss")
    best = min(data, key=lambda r: float(r["val_mae_loss"]))
    image, draw = canvas("V2  /  Model selection", "subj01  /  seed 42  /  x = epoch  /  "
                         f"gold line = lowest validation MAE loss at epoch {best['epoch']}", 486)
    for j, (metric, title, ticks) in enumerate([
        ("mae_loss", "MAE loss", [1, 1.13, 1.26, 1.39, 1.52]),
        ("coarse_loss", "Coarse loss", [.14, .155, .17, .185, .20])
    ]):
        series = [(split, [float(r[f"{split}_{metric}"]) for r in data]) for split in ("train", "val")]
        lines(draw, 24 + j * 660, title, list(range(1, 31)), series, ticks, 3 if j else 2,
              highlight=int(best["epoch"]))
    image.save(out / "v2_loss.png")


def curves(out):
    data = [r for r in rows("mask_sweep") if r["selection"] == "top1"]
    masks = sorted({int(r["train_mask"]) for r in data})
    image, draw = canvas("Training mask sweep", "Validation  /  two subjects  /  seed 42  /  "
                         "x = training mask (%)  /  gold line = 75%  /  completion evaluated at 75%", 486)
    for j, (key, title, ticks, digits) in enumerate([
        ("top1", "Top-1 (%)", [40, 42, 44, 46, 48], 0),
        ("psnr75_correct", "Masked PSNR (dB)", [18.30, 18.39, 18.48, 18.57, 18.66], 2)
    ]):
        series = []
        for group in ("G0", "G3"):
            values = [mean(float(r[key]) for r in data if r["group"] == group
                           and int(r["train_mask"]) == m) for m in masks]
            series.append((group, [v * 100 if j == 0 else v for v in values]))
        lines(draw, 24 + j * 660, title, masks, series, ticks, digits, highlight=75)
    image.save(out / "mask_sweep.png")

    data = [r for r in rows("training_loss") if r["subject"] == "subj01" and int(r["epoch"]) <= 10]
    image, draw = canvas("Unweighted losses during joint training", "subj01  /  seed 42  /  "
                         "95% training mask  /  x = joint epoch after any warm-up  /  separate y scales", 486)
    for j, (key, title, ticks) in enumerate([
        ("clip_loss", "CLIP loss", [0, .45, .9, 1.35, 1.8]),
        ("mae_loss", "MAE loss", [.66, .68, .70, .72, .74])
    ]):
        series = [(g, [float(r[key]) for r in sorted(data, key=lambda r: int(r["epoch"]))
                       if r["group"] == g]) for g in ("G0", "G3")]
        lines(draw, 24 + j * 660, title, list(range(1, 11)), series, ticks, 2)
    image.save(out / "training_loss.png")


def paired(out):
    test = rows("final_test")
    retrieval_chart([dict(subject=r["subject"], group=r["group"],
                          scores={"top1": {"retrieval": {k: float(r[k]) for k in ("top1", "top5", "candidates")}}})
                     for r in test], out / "retrieval.svg")
    index = {(r["subject"], r["seed"], r["group"]): r for r in test}
    keys = sorted({(sub, seed) for sub, seed, _ in index})
    image, draw = canvas("Paired changes on the test split", "G3 minus G0  /  75% training and evaluation mask  /  "
                         "1,000 candidates per run  /  mean across six pairs", 552)
    text(draw, 32, 128, "Subject   /   seed", 19)
    for i, (sub, seed) in enumerate(keys):
        text(draw, 32, 177 + i * 52, f"{sub}     /     {seed}", 19)
    draw.rectangle((26, 473, 1310, 535), fill="#eff4f7")
    text(draw, 32, 505, "Mean", 21)
    for x, metric, title, unit, scale, fmt in [
        (240, "top1", "Top-1", "percentage points", 105, "+.2f"),
        (780, "psnr75_correct", "Masked PSNR", "dB", 2700, "+.4f")
    ]:
        text(draw, x, 128, f"{title}  ({unit})", 20)
        delta = [(float(index[s, k, "G3"][metric]) - float(index[s, k, "G0"][metric]))
                 * (100 if metric == "top1" else 1) for s, k in keys]
        mid = x + (30 if metric == "top1" else 185)
        draw.line((mid, 154, mid, 459), fill=MUTED, width=2)
        for i, v in enumerate(delta + [mean(delta)]):
            y = 177 + 52 * i if i < len(delta) else 505
            c = GREEN if v >= 0 else RED
            draw.line((mid, y, mid + scale * v, y), fill=c, width=16)
            text(draw, x + 435, y, format(v, fmt), 20, c, "rm")
    image.save(out / "paired.png")


def samples(out):
    cases = [("subj01", 3077, "Sailboat"), ("subj02", 3049, "Surfer")]
    image, draw = canvas("When details disappear", "Test examples  /  seed 42  /  same mask for both models  /  "
                         "grey = hidden  /  100% = no visible patches", 674, 1544)
    columns = ["visible_75", "G3_75", "visible_90", "G0_90", "G3_90", "G3_100"]
    for i, (subject, stim, label) in enumerate(cases):
        y = 152 + 250 * i
        for j, value in enumerate([label, subject, f"ID {stim}"]):
            text(draw, 24, y + 80 + j * 31, value, 19, INK if not j else MUTED)
        for j, name in enumerate(columns):
            x = 140 + 232 * j
            if not i:
                text(draw, x + 112, 124, name.replace("_", "  ") + "%", 19, INK, "mm")
            with Image.open(ROOT / "samples" / f"{subject}_{stim}_{name}.png") as im:
                image.paste(im, (x, y))
    image.save(out / "failure_cases.png")

    image, draw = canvas("V2  /  Two-stage reconstruction", "subj01  /  seed 42  /  no visible input patches  /  "
                         "whole-image PSNR", 658, 810)
    for i, stim in enumerate((3077, 3049)):
        y = 148 + 246 * i
        text(draw, 38, y + 112, f"ID {stim}", 21)
        for j, name in enumerate(("coarse", "pred")):
            x = 212 + 274 * j
            if not i:
                text(draw, x + 112, 120, ("Coarse", "Refined")[j], 19, INK, "mm")
            with Image.open(ROOT / "samples" / f"V2_subj01_{stim}_{name}.png") as im:
                image.paste(im, (x, y))
    image.save(out / "two_stage.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    history(out)
    curves(out)
    paired(out)
    samples(out)
    print(out.resolve())


if __name__ == "__main__":
    main()
