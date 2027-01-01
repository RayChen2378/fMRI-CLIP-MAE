"""从头运行 G0–G3，预热仅在所选组需要时执行。"""
import math
from contextlib import closing

import torch
from torch.utils.data import DataLoader

from fmri import checkpoint
from fmri.config import BATCH_SIZE, LR, parse_args, save_json, settings
from fmri.data import BrainImages, DIMS, batches, collate, fingerprint, load_records
from fmri.engine import optimizer_for, train_epoch, validate
from fmri.model import build_model, load_clip, seed_all


def scores(val):
    result = {"top1": (val["top1"], val["top5"])}
    if "masked_psnr90" in val:
        result["psnr90"] = (val["masked_psnr90"],)
    return result


def should_stop(epoch, best, cfg):
    if epoch >= cfg["max_epochs"]:
        return True
    # 预热跑满指定轮数。联合阶段需两个指标都用尽耐心值。
    return (cfg["mode"] == "joint" and epoch >= cfg["min_epochs"] and
            all(epoch - row["epoch"] >= cfg["patience"] for row in best.values()))


def fit(args, cfg, records, validation, vision, warm_state=None):
    group, seed, dim = cfg["group"], cfg["seed"], cfg["beta_dim"]
    path = args.out / cfg["subject"] / str(seed) / group
    path.mkdir(parents=True, exist_ok=True)
    done, last = path / "result.json", path / "last.pt"
    if done.exists() and (args.resume or group == "warm"):
        print(f"复用已完成的 {path}", flush=True)
        return checkpoint.read(path / "best_top1.pt", cfg)
    if any(path.iterdir()) and not args.resume:
        raise FileExistsError(f"{path} 已有文件，请使用 --resume 或更换 --out")
    state = checkpoint.read(last, cfg) if args.resume and last.exists() else None
    if args.resume and not state and any(path.iterdir()):
        raise FileNotFoundError(f"{path} 缺少可恢复的 last.pt，请更换 --out")
    print(f"训练 {path}", flush=True)
    model = build_model(dim, seed, args.device, cfg["mask_ratio"], group == "warm", args.download)
    history, best = [], {}
    if state:
        checkpoint.restore(model, state)
        history, best = state["history"], state["best"]
    elif warm_state:
        checkpoint.restore(model, warm_state, warm=True)
    # 从预热转入联合训练时创建新优化器，只在同一阶段断点续训时恢复动量。
    opt = optimizer_for(model, cfg["brain_lr"])
    if state:
        opt.load_state_dict(state["optimizer"])
        del state
    save_json(path / "config.json", cfg)
    rng = torch.Generator()
    with closing(BrainImages(records["train"], dim)) as data:
        loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, generator=rng, collate_fn=collate)
        while not should_stop(len(history), best, cfg):
            epoch = len(history) + 1
            rng.manual_seed(seed + epoch)
            seed_all(seed + epoch)
            tr, weight = train_epoch(model, loader, vision, opt, cfg, epoch, args.device)
            val = validate(model, validation, vision, cfg, args.device)
            if not all(math.isfinite(v) for v in val.values()):
                raise FloatingPointError(val)
            history.append(dict(epoch=epoch, train=tr, val=val, lambda_mae=weight))
            for key, score in scores(val).items():
                if key not in best or score > tuple(best[key]["score"]):
                    best[key] = dict(epoch=epoch, score=score, val=val)
                    checkpoint.save(path / f"best_{key}.pt", model, epoch, cfg)
            checkpoint.save(last, model, epoch, cfg, optimizer=opt.state_dict(), history=history, best=best)
            save_json(path / "history.json", history)
            print(f"{group} {epoch}/{cfg['max_epochs']} λ={weight:g} {scores(val)}", flush=True)
    save_json(path / "history.json", history)
    save_json(done, dict(epochs=len(history), best=best))
    return checkpoint.read(path / "best_top1.pt", cfg)


def main():
    args = parse_args()
    groups = settings()
    vision = load_clip(args.device, args.download)
    for subject in args.subjects:
        records = load_records(args.data, subject)
        signature = fingerprint(records)
        val = batches(records["val"], DIMS[subject], BATCH_SIZE)
        for seed in args.seeds:
            warm = None
            for group in args.groups:
                opts = groups[group]
                if opts["warm_epochs"] and warm is None:
                    warm_opts = dict(warm_epochs=opts["warm_epochs"], brain_lr=LR, schedule=[1.])
                    cfg = checkpoint.contract(subject, seed, "warm", warm_opts, signature,
                                              args.mask_ratio, args.device)
                    warm = fit(args, cfg, records, val, vision)
                init = warm if opts["warm_epochs"] else None
                cfg = checkpoint.contract(subject, seed, group, opts, signature,
                                          args.mask_ratio, args.device, init["epoch"] if init else None)
                fit(args, cfg, records, val, vision, init)


if __name__ == "__main__":
    main()
