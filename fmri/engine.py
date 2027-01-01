"""训练与验证。共享同一脑向量，验证时在完整候选库上计算排名。"""
from collections import defaultdict

import torch

from .config import LR, WEIGHT_DECAY
from .data import fixed_noise, rgb_tensor
from .metrics import clip_loss, masked_loss, masked_psnr, patchify, retrieval, to_rgb
from .model import clip_target


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def optimizer_for(model, brain_lr):
    params = [p for p in model.parameters() if p.requires_grad]
    if brain_lr != LR:
        head = [p for k, p in model.named_parameters() if p.requires_grad and not k.startswith("brain.")]
        params = [dict(params=model.brain.parameters(), lr=brain_lr), dict(params=head, lr=LR)]
    return torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)


def train_epoch(model, loader, vision, opt, cfg, epoch, device):
    model.train()
    count, sums = 0, defaultdict(float)
    schedule = cfg["schedule"]
    weight = schedule[min(epoch - 1, len(schedule) - 1)] if model.joint else 0.
    for step, (beta, images, ids) in enumerate(loader, 1):
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            z = model.brain(beta.to(device))
            target = clip_target(images, *vision, device)
            terms = {"clip_loss": clip_loss(model.clip_features(z), target, model.logit_scale)}
            loss = terms["clip_loss"]
            if model.joint:
                image = rgb_tensor(images, device)
                noise = fixed_noise(ids, model.npatches, cfg["seed"] + 10000 + epoch, device)
                pred, mask = model.predict(z, image, noise, cfg["mask_ratio"])
                patches = patchify((image - model.pixel_mean) / model.pixel_std, model.patch)
                terms["mae_loss"] = masked_loss(pred, patches, mask)
                loss = loss + weight * terms["mae_loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"第 {epoch} 轮出现非有限损失")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        count += len(ids)
        for key, value in dict(terms, loss=loss).items():
            sums[key] += value.detach().item() * len(ids)
        if step % 100 == 0:
            print(f"  {epoch=} {step}/{len(loader)} loss={sums['loss']/count:.5f}", flush=True)
    return {k: v / count for k, v in sums.items()}, weight


@torch.no_grad()
def validate(model, batches, vision, cfg, device):
    model.eval()
    predictions, targets = [], []
    sums = defaultdict(float)
    for beta, images, ids in batches:
        with autocast(device):
            z = model.brain(beta.to(device))
            predictions.append(model.clip_features(z).float().cpu())
            targets.append(clip_target(images, *vision, device).float().cpu())
            if not model.joint:
                continue
            image = rgb_tensor(images, device)
            noise = fixed_noise(ids, model.npatches, cfg["seed"] + 20000, device)
            for key, rate in [("masked_psnr", cfg["mask_ratio"]), ("masked_psnr90", .90)]:
                pred, mask = model.predict(z, image, noise, rate)
                sums[key] += masked_psnr(to_rgb(pred, model), image, mask, model.patch).sum().item()
                if key == "masked_psnr":
                    target = patchify((image - model.pixel_mean) / model.pixel_std, model.patch)
                    sums["mae_loss"] += masked_loss(pred, target, mask).item() * len(ids)
    pred, target = torch.cat(predictions), torch.cat(targets)
    result = retrieval(pred, target)
    result["clip_loss"] = clip_loss(pred, target, model.logit_scale.detach().cpu()).item()
    result.update({k: v / len(pred) for k, v in sums.items()})
    return result
