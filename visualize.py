"""将评价结果绘成检索图和逐刺激补全对照图，不需要加载模型。"""
import argparse
import csv
import html
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


def test_table(results, dest):
    """每个被试、种子、模型保留一行，去除本地路径。"""
    records = []
    for r in results:
        block = r["scores"]["top1"]
        row = dict(subject=r["subject"], seed=r["seed"], group=r["group"],
                   train_mask=round(100 * r["train_mask"]), epoch=r["epochs"]["top1"],
                   mask_seed=r["mask_seed"], shuffle_seed=r["shuffle_seed"], **block["retrieval"])
        for rate, conditions in block["conditions"].items():
            for condition, metrics in conditions.items():
                for metric, value in metrics.items():
                    row[f"{metric}{round(float(rate) * 100)}_{condition}"] = value
        records.append(row)
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def retrieval_chart(results, dest):
    groups = sorted({row["group"] for row in results})
    subjects = sorted({row["subject"] for row in results})
    height = 135 + len(subjects) * (44 + len(groups) * 44)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 810 {height}" width="810" height="{height}">',
        f'<rect width="810" height="{height}" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#17344a">',
        '<text x="26" y="34" font-size="22" font-weight="bold">NSD · 图像检索</text>',
        '<text x="170" y="76" font-weight="bold">Top-1</text>',
        '<text x="485" y="76" font-weight="bold">Top-5</text>',
    ]
    y = 85
    for subject in subjects:
        y += 29
        svg.append(f'<text x="26" y="{y}" font-weight="bold">{html.escape(subject)}</text>')
        for group in groups:
            rows = [r["scores"]["top1"]["retrieval"] for r in results
                    if r["subject"] == subject and r["group"] == group]
            y += 44
            if not rows:
                continue
            label = f"{html.escape(group)} · n={len(rows)}"
            svg.append(f'<text x="40" y="{y}">{label}</text>')
            color = {"G0": "#355c85", "G1": "#a06132", "G2": "#735897", "G3": "#05776c"}[group]
            for metric, x in [("top1", 170), ("top5", 485)]:
                v = mean(b[metric] for b in rows)
                svg.extend([
                    f'<rect x="{x}" y="{y-15}" width="212" height="16" fill="#edf2f5"/>',
                    f'<rect x="{x}" y="{y-15}" width="{212*v:.2f}" height="16" fill="{color}"/>',
                    f'<text x="{x+225}" y="{y}" fill="{color}" font-weight="bold">{v:.2%}</text>',
                ])
        y += 15
    n = results[0]["scores"]["top1"]["retrieval"]["candidates"]
    svg.append(f'<text x="26" y="{height-14}" font-size="14">测试集每次 {int(n):,} 张候选图像 · n 为种子数 · 各列从 0 至 100%</text>')
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg), encoding="utf-8")


def image_grid(folder, groups):
    ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
    font = ImageFont.load_default(size=17)
    for rate in (75, 90, 100):
        names = ["original", "visible", *groups]
        sheet = Image.new("RGB", (90 + len(names) * 232, 48 + len(ids) * 232), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((9, 14), f"{rate}%", fill="#25475b", font=font)
        for i, stim in enumerate(ids):
            y = 44 + i * 232
            draw.text((10, y + 104), str(stim), fill="#25475b", font=font)
            for j, name in enumerate(names):
                x = 90 + 232 * j
                if i == 0:
                    draw.text((x + 80, 14), name, fill="#25475b", font=font)
                with Image.open(folder / f"{i}_{name}_{rate}.png") as image:
                    sheet.paste(image, (x, y))
        sheet.save(folder / f"grid_{rate}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="包含 summary.json 的测试目录")
    args = parser.parse_args()
    rows = json.loads((args.folder / "summary.json").read_text(encoding="utf-8"))["results"]
    test_table(rows, args.folder / "final_test.csv")
    retrieval_chart(rows, args.folder / "retrieval.svg")
    for subject, seed in sorted({(r["subject"], r["seed"]) for r in rows}):
        groups = sorted(r["group"] for r in rows if (r["subject"], r["seed"]) == (subject, seed))
        image_grid(args.folder / subject / str(seed), groups)


if __name__ == "__main__":
    main()
