"""检查分片与集合划分，按训练代码的规则预处理样本并写入本地索引。"""
import argparse
from contextlib import closing

from fmri.config import add_paths, save_json
from fmri.data import BrainImages, DIMS, fingerprint, load_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--subjects", nargs="+", choices=DIMS, default=["subj01"])
    parser.add_argument("--full", action="store_true", help="逐条解码图像并检查体素，默认抽查各集合首条")
    args = parser.parse_args()
    dest = args.out / "manifests"
    dest.mkdir(parents=True, exist_ok=True)
    for subject in args.subjects:
        records = load_records(args.data, subject)
        splits = {}
        for split, rows in records.items():
            count = len(rows) if args.full else 1
            with closing(BrainImages(rows, DIMS[subject])) as data:
                for i in range(count):
                    _, image, _ = data[i]
                    image.close()
            splits[split] = dict(count=len(rows), decoded=count, ids=[r["image_id"] for r in rows])
            print(f"{subject}/{split}  样本 {len(rows)}  解码 {count}  首个 ID {rows[0]['image_id']}")
        manifest = dict(subject=subject, dim=DIMS[subject], dataset_sha256=fingerprint(records),
                        aggregation="mean_of_three_rows", splits=splits)
        save_json(dest / f"{subject}.json", manifest)


if __name__ == "__main__":
    main()
