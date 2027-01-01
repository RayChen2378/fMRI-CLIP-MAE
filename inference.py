"""输入单个刺激编号，用同一份验证集选出的权重做检索或补全。"""
from contextlib import closing

import torch
from torch.nn import functional as F

from evaluate import MASK_SEED, examples
from fmri import checkpoint
from fmri.config import BATCH_SIZE, parse_args, save_json
from fmri.data import BrainImages, DIMS, fixed_noise, load_records, rgb_tensor
from fmri.engine import autocast
from fmri.metrics import to_rgb
from fmri.model import build_model, clip_target, load_clip


def rank_images(query, data, vision, device):
    # 候选库只读取图像，不使用候选刺激的脑信号。
    features = []
    for start in range(0, len(data), BATCH_SIZE):
        images = [data.image(i) for i in range(start, min(start + BATCH_SIZE, len(data)))]
        with autocast(device):
            features.append(clip_target(images, *vision, device).float().cpu())
    scores = F.normalize(query.float().cpu(), dim=-1) @ F.normalize(torch.cat(features), dim=-1).T
    values, indices = scores[0].topk(min(5, len(data)))
    return [{"rank": rank, "image_id": data.records[i]["image_id"], "cosine": score}
            for rank, (i, score) in enumerate(zip(indices.tolist(), values.tolist()), 1)]


@torch.no_grad()
def main():
    args = parse_args(inference=True)
    subject, seed, group = args.subjects[0], args.seeds[0], args.groups[0]
    records = load_records(args.data, subject)
    rows = records[args.split]
    index = next((i for i, r in enumerate(rows) if r["image_id"] == args.image_id), None)
    if index is None:
        raise ValueError(f"刺激 {args.image_id} 不属于 {subject}/{args.split}，请查看预处理清单")
    state = checkpoint.selected(args, subject, seed, group, records)
    device = args.device
    completion = args.task != "retrieval"
    model = build_model(DIMS[subject], seed, device, args.mask_ratio, warm=not completion,
                        download=args.download)
    if not completion:
        state = {**state, "trainable": {k: v for k, v in state["trainable"].items()
                                        if not k.startswith("decoder.")}}
    checkpoint.restore(model, state)
    model.eval()
    folder = args.out / "inference" / subject / str(seed) / group / args.split / str(args.image_id)
    folder = folder / f"{args.task}_{round(args.rate * 100)}"
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(subject=subject, split=args.split, image_id=args.image_id, seed=seed,
                  group=group, epoch=state["epoch"], train_mask=args.mask_ratio)
    with closing(BrainImages(rows, DIMS[subject])) as data:
        beta, image, identity = data[index]
        with autocast(device):
            z = model.brain(beta.unsqueeze(0).to(device))
            if args.task != "completion":
                query = model.clip_features(z)
        if completion:
            pixels = rgb_tensor([image], device)
            noise = fixed_noise([identity], model.npatches, MASK_SEED, device)
            with autocast(device):
                pred, mask = model.predict(z, pixels, noise, args.rate)
            if args.rate == 1 and not mask.bool().all():
                raise RuntimeError("全遮挡条件仍含可见图块")
            examples(folder, group, [identity], pixels, to_rgb(pred, model), mask, model.patch, args.rate)
            result.update(mask=args.rate, mask_seed=MASK_SEED, visible_patches=int((1 - mask).sum()))
        if args.task != "completion":
            vision = load_clip(device, args.download)
            result.update(candidates=len(rows), top5=rank_images(query, data, vision, device))
    save_json(folder / "prediction.json", result)
    print(folder / "prediction.json")


if __name__ == "__main__":
    main()
