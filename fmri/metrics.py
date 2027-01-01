"""检索在整个候选库上计算。重建只评估被遮挡的像素。"""
import math

import torch
from torch.nn import functional as F


def patchify(image, patch):
    b, c, h, w = image.shape
    if c != 3 or h != w or h % patch:
        raise ValueError("输入需要可整除的 RGB 方形图像")
    grid = h // patch
    return (image.reshape(b, 3, grid, patch, grid, patch)
            .permute(0, 2, 4, 3, 5, 1).reshape(b, -1, patch * patch * 3))


def unpatchify(patches, patch):
    b, n, features = patches.shape
    g = math.isqrt(n)
    if g * g != n or features != patch * patch * 3:
        raise ValueError("图块维度不匹配")
    return (patches.reshape(b, g, g, patch, patch, 3)
            .permute(0, 5, 1, 3, 2, 4).reshape(b, 3, g * patch, g * patch))


def clip_loss(pred, target, logit_scale):
    logits = pred.float() @ target.float().T * logit_scale.float().exp().clamp(max=100)
    labels = torch.arange(len(pred), device=pred.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def masked_loss(pred, target, mask):
    error = (pred.float() - target.float()).square().mean(-1)
    return (error * mask).sum() / mask.sum()


def retrieval(pred, target):
    sim = F.normalize(pred.float(), dim=-1) @ F.normalize(target.float(), dim=-1).T
    labels = torch.arange(len(sim), device=sim.device)
    top = sim.topk(min(5, len(sim)), 1).indices
    return dict(top1=(sim.argmax(1) == labels).float().mean().item(),
                top5=(top == labels[:, None]).any(1).float().mean().item(),
                cosine=sim.diag().mean().item(), candidates=len(sim))


def to_rgb(pred, model):
    raw = unpatchify(pred.float(), model.patch) * model.pixel_std + model.pixel_mean
    return raw.clamp(0, 1)


def masked_psnr(rgb, image, mask, patch):
    err = patchify(rgb - image, patch).square().mean(-1)
    mse = (err * mask).sum(1) / mask.sum(1)
    return -10 * mse.clamp_min(1e-12).log10()


def reconstruction(rgb, image, mask, patch):
    """局部 SSIM 在每个隐藏图块内使用 7×7 滑窗，再按图像汇总。"""
    x, y = [patchify(t, patch)[mask.bool()].reshape(-1, patch, patch, 3).permute(0, 3, 1, 2)
            for t in (rgb, image)]

    def pool(v):
        return F.avg_pool2d(v, 7, 1)

    a, b = pool(x), pool(y)
    cov = (pool(x * y) - a * b) * (49 / 48)
    var = (pool(x * x) + pool(y * y) - a * a - b * b) * (49 / 48)
    ssim = ((2 * a * b + .0001) * (2 * cov + .0009)
            / ((a * a + b * b + .0001) * (var + .0009)))
    return torch.stack((masked_psnr(rgb, image, mask, patch), ssim.reshape(len(image), -1).mean(1)), 1)
