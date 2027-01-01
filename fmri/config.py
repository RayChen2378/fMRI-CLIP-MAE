"""实验配置、路径和命令行入口。"""
import argparse
import ctypes
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
import yaml

from .data import DIMS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiments.yaml"
DEFAULTS = yaml.safe_load(CONFIG.with_name("defaults.yaml").read_text(encoding="utf-8"))
BATCH_SIZE = DEFAULTS["batch_size"]
LR = DEFAULTS["lr"]
WEIGHT_DECAY = DEFAULTS["weight_decay"]
MIN_EPOCHS = DEFAULTS["min_epochs"]
PATIENCE = DEFAULTS["patience"]
BUDGET = DEFAULTS["budget"]
MASK_RATIOS = [i / 100 for i in range(50, 100, 5)]
if DEFAULTS["train_mask"] not in MASK_RATIOS or not 1 <= MIN_EPOCHS <= BUDGET:
    raise ValueError("请检查默认遮挡率及轮次预算")


@lru_cache(maxsize=1)
def prepare_cuda():
    """Windows Conda 的 cuDNN 有时位于环境的 Library/bin，仅在当前进程注册。"""
    prefix = Path(sys.prefix)
    if sys.platform != "win32" or not (prefix / "conda-meta").is_dir():
        return
    lib = prefix / "Library" / "bin"
    bundled = Path(torch.__file__).parent / "lib"
    if not lib.is_dir() or any(bundled.glob("cudnn64_*.dll")):
        return
    # cuDNN 会按名称动态查找图执行和卷积等子库，仅加载主 DLL 仍可能失败。
    handle = os.add_dll_directory(str(lib))
    libraries = [ctypes.WinDLL(str(dll)) for dll in sorted(lib.glob("cudnn*64_*.dll"))]
    return handle, libraries


def add_paths(parser):
    parser.add_argument("--data", type=Path, default=Path(DEFAULTS["data"]), help="WebDataset 根目录")
    parser.add_argument("--out", type=Path, default=Path(DEFAULTS["out"]))


def parse_args(evaluate=False, inference=False):
    title = "NSD 单样本推理" if inference else "NSD 正式评价" if evaluate else "NSD 双分支训练"
    parser = argparse.ArgumentParser(description=title)
    add_paths(parser)
    parser.add_argument("--subjects", nargs="+", choices=DIMS, default=["subj01"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--groups", nargs="+", choices=["G0", "G1", "G2", "G3"], default=["G3"])
    parser.add_argument("--mask-ratio", type=float, choices=MASK_RATIOS, default=DEFAULTS["train_mask"],
                        help="训练遮挡率，正式版本 0.75")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--download", action="store_true", help="允许从 Hugging Face 获取视觉骨干")
    if evaluate or inference:
        parser.add_argument("--checkpoint", type=Path, help="单组评价时指定 best_top1.pt")
    else:
        parser.add_argument("--resume", action="store_true", help="恢复上次训练，跳过已完成组")
    if inference:
        parser.add_argument("--split", choices=("val", "test"), default="test")
        parser.add_argument("--image-id", type=int, required=True, help="所选集合中的 coco73k 编号")
        parser.add_argument("--rate", type=float, choices=[.75, .9, 1.], default=.75,
                            help="推理遮挡率，与训练遮挡率分开指定")
        parser.add_argument("--task", choices=("both", "completion", "retrieval"), default="both")
    a = parser.parse_args()
    for items in (a.subjects, a.seeds, a.groups):
        if len(set(items)) != len(items):
            parser.error("被试、种子或组别不能重复")
    if any(s < 0 or s > 2**32 - 1 - BUDGET for s in a.seeds):
        parser.error("种子超出范围")
    if (inference or getattr(a, "checkpoint", None)) and len(a.subjects) * len(a.seeds) * len(a.groups) != 1:
        parser.error("推理或指定权重时只能选择单个被试、种子和组别")
    if a.device == "cuda":
        prepare_cuda()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("正式实验需要支持 BF16 的 CUDA 显卡。CPU 调试请用 --device cpu")
    a.device = torch.device(a.device)
    a.out = a.out / f"mask{round(a.mask_ratio * 100)}"
    return a


def settings():
    groups = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if len({row["warm_epochs"] for row in groups.values() if row["warm_epochs"]}) > 1:
        raise ValueError("复用同一预热模型的组必须采用相同的预热轮数")
    for name, row in groups.items():
        epochs = row["warm_epochs"]
        if not isinstance(epochs, int) or not 0 <= epochs <= BUDGET - MIN_EPOCHS or not row["schedule"]:
            raise ValueError(f"无效轮数或调度 {name}")
        if not all(math.isfinite(v) and v > 0 for v in [row["brain_lr"], *row["schedule"]]):
            raise ValueError(f"学习率及损失权重须为正数 {name}")
    return groups


def save_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
