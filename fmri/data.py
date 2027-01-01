"""直接读取 NSD 的预处理 WebDataset 分片，不解压到硬盘。"""
import hashlib
import io
import json
import tarfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DIMS = {"subj01": 15724, "subj02": 14278}
SIZES = {"train": 8700, "val": 300, "test": 1000}
SUFFIXES = (".nsdgeneral.npy", ".coco73k.npy", ".jpg")


def scan_split(root, split, subject):
    records = []
    for path in sorted((root / split).glob(f"{split}_{subject}_*.tar")):
        groups = {}
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                for suffix in SUFFIXES:
                    if member.name.endswith(suffix):
                        key = member.name[:-len(suffix)]
                        group = groups.setdefault(key, {})
                        if suffix in group:
                            raise ValueError(f"重复字段 {path.name}/{member.name}")
                        group[suffix] = member
                        break
            for key, group in sorted(groups.items()):
                if set(group) != set(SUFFIXES):
                    raise ValueError(f"样本缺少字段 {path.name}/{key}")
                with archive.extractfile(group[".coco73k.npy"]) as stream:
                    image_id = int(np.load(io.BytesIO(stream.read()), allow_pickle=False).reshape(-1)[0])
                records.append(dict(tar=path, key=key, image_id=image_id,
                                    image=group[".jpg"], beta=group[".nsdgeneral.npy"]))
    if not records:
        raise FileNotFoundError(root / split / f"{split}_{subject}_*.tar")
    if len({r["image_id"] for r in records}) != len(records):
        raise ValueError(f"{split} 中存在重复的刺激编号")
    return records


def load_records(root, subject):
    records, seen = {}, set()
    for split, expected in SIZES.items():
        rows = scan_split(Path(root), split, subject)
        if len(rows) != expected:
            raise ValueError(f"{subject}/{split} 要求 {expected} 条，实际 {len(rows)} 条")
        ids = {r["image_id"] for r in rows}
        if ids & seen:
            raise ValueError(f"{split} 与其他集合存在相同的刺激")
        seen.update(ids)
        records[split] = rows
    return records


def fingerprint(records, legacy=False):
    # 新版按分片名、样本顺序和文件大小识别数据划分，换机器时可以迁移。
    layout = {}
    for split, rows in records.items():
        files = sorted({r["tar"] for r in rows})
        if legacy:
            files = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        else:
            files = [(p.name, p.stat().st_size) for p in files]
        layout[split] = dict(ids=[r["image_id"] for r in rows], files=files)
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


class BrainImages(Dataset):
    def __init__(self, records, dim):
        self.records = records
        self.dim = dim
        self.handles = {}

    def __len__(self):
        return len(self.records)

    def read(self, row, field):
        path = row["tar"]
        if path not in self.handles:
            self.handles[path] = tarfile.open(path, "r:")
        with self.handles[path].extractfile(row[field]) as stream:
            return stream.read()

    def image(self, index):
        row = self.records[index]
        with Image.open(io.BytesIO(self.read(row, "image"))) as image:
            rgb = image.convert("RGB")
        if rgb.size != (224, 224):
            raise ValueError(f"{row['key']} 需要 224 × 224 RGB 图像")
        return rgb

    def __getitem__(self, index):
        row = self.records[index]
        beta = np.load(io.BytesIO(self.read(row, "beta")), allow_pickle=False).astype(np.float32)
        if beta.shape != (3, self.dim) or not np.isfinite(beta).all():
            raise ValueError(f"无效体素记录 {row['key']}, shape={beta.shape}")
        return torch.from_numpy(beta.mean(axis=0)), self.image(index), row["image_id"]

    def close(self):
        for archive in self.handles.values():
            archive.close()
        self.handles.clear()


def collate(rows):
    brain, images, ids = zip(*rows)
    return torch.stack(brain), list(images), list(ids)


def batches(rows, dim, batch_size):
    with closing(BrainImages(rows, dim)) as data:
        return list(DataLoader(data, batch_size=batch_size, collate_fn=collate))


def rgb_tensor(images, device):
    return torch.stack([torch.from_numpy(np.array(im, dtype=np.float32) / 255).permute(2, 0, 1)
                        for im in images]).to(device)


def fixed_noise(ids, npatches, seed, device):
    # 遮挡位置只由实验种子和刺激编号决定，与批次顺序无关。
    result = []
    for identity in ids:
        digest = hashlib.sha256(f"{seed}:{identity}".encode()).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))
        result.append(torch.rand(npatches, generator=rng))
    return torch.stack(result).to(device)
