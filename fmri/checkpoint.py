"""只存可训练参数。恢复训练时另存优化器和已完成轮次。"""
import json
from pathlib import Path

import torch

from .config import BATCH_SIZE, BUDGET, LR, MIN_EPOCHS, PATIENCE, WEIGHT_DECAY
from .data import DIMS, fingerprint
from .model import CLIP_ID, MAE_ID

VERSION = "nsd-adaln-1"
LEGACY = "mlp_adaln_visible_v1"


def contract(subject, seed, group, options, signature, ratio, device, warm_epoch=None):
    warm = group == "warm"
    return dict(
        subject=subject, seed=seed, group=group, beta_dim=DIMS[subject],
        dataset_sha256=signature, mode="clip" if warm else "joint",
        mask_ratio=ratio, batch_size=BATCH_SIZE, amp=device.type == "cuda",
        clip_model=CLIP_ID, mae_model=None if warm else MAE_ID,
        lr=LR, brain_lr=options["brain_lr"], weight_decay=WEIGHT_DECAY,
        schedule=options["schedule"], warm_epoch=warm_epoch,
        max_epochs=options["warm_epochs"] if warm else BUDGET - options["warm_epochs"],
        min_epochs=MIN_EPOCHS, patience=PATIENCE, select_clip="top1_then_top5",
        select_mae="masked_psnr90",
    )


def save(path, model, epoch, cfg, **extra):
    trainable = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(version=VERSION, epoch=epoch, trainable=trainable, contract=cfg, **extra), tmp)
    tmp.replace(path)


def read(path, expected=None):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("version") not in (VERSION, LEGACY):
        raise ValueError(f"不支持的权重版本 {path}")
    if expected is not None and (state["version"] != VERSION or state["contract"] != expected):
        raise ValueError(f"数据划分或训练配置不一致 {path}")
    return state


@torch.no_grad()
def restore(model, state, warm=False):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if warm:
        params = {k: p for k, p in params.items()
                  if k.startswith(("brain.", "clip_head.")) or k == "logit_scale"}
    weights = state["trainable"]
    if set(params) != set(weights) or any(weights[k].shape != p.shape for k, p in params.items()):
        raise ValueError("模型参数名或维度与权重不匹配")
    for name, param in params.items():
        param.copy_(weights[name])


def check_test(state, subject, seed, group, ratio, records):
    cfg = state["contract"]
    expected = dict(subject=subject, seed=seed, beta_dim=DIMS[subject], mask_ratio=ratio,
                    mode="joint", clip_model=CLIP_ID, mae_model=MAE_ID,
                    select_clip="top1_then_top5", select_mae="masked_psnr90")
    if (cfg.get("smoke") or cfg.get("group", "G0") != group or
            any(cfg.get(k) != v for k, v in expected.items())):
        raise ValueError("测试权重与指定被试、种子、组别或训练设置不一致")
    if cfg["dataset_sha256"] != fingerprint(records, legacy=state["version"] == LEGACY):
        raise ValueError("数据划分与权重不匹配，旧版权重还要求原始分片路径和修改时间一致")


def selected(args, subject, seed, group, records):
    path = args.checkpoint or args.out / subject / str(seed) / group / "best_top1.pt"
    if path.name != "best_top1.pt":
        raise ValueError("评价和推理仅使用 best_top1.pt")
    state = read(path)
    check_test(state, subject, seed, group, args.mask_ratio, records)
    log = path.with_name("history.json")
    if log.exists():
        history = json.loads(log.read_text(encoding="utf-8"))
        best = max(history, key=lambda r: (r["val"]["top1"], r["val"]["top5"]))
        if state["epoch"] != best["epoch"]:
            raise ValueError("权重轮次与验证排名不一致")
    return state
