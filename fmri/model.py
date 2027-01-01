"""共享脑编码器、冻结视觉骨干和可训练的 AdaLN。"""
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor, ViTMAEForPreTraining

from .config import DEFAULTS

CLIP_ID = DEFAULTS["clip_model"]
MAE_ID = DEFAULTS["mae_model"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_clip(device, download=False):
    clip = CLIPModel.from_pretrained(CLIP_ID, local_files_only=not download)
    processor = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=not download, backend="pil")
    return clip.requires_grad_(False).eval().to(device), processor


@torch.no_grad()
def clip_target(images, clip, processor, device):
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    visual = clip.vision_model(pixel_values=pixels)
    return F.normalize(clip.visual_projection(visual.pooler_output), dim=-1)


class BrainMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 512), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(512, 512), nn.LayerNorm(512),
        )

    def forward(self, beta):
        return self.net(beta)


class AdaLNNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.affine = nn.Sequential(nn.SiLU(), nn.Linear(512, 2 * norm.normalized_shape[0]))
        nn.init.zeros_(self.affine[-1].weight)
        nn.init.zeros_(self.affine[-1].bias)
        self.condition = None

    def forward(self, tokens):
        if self.condition is None:  # 关闭脑调制的对照
            return self.norm(tokens)
        shift, scale = self.affine(self.condition).chunk(2, dim=-1)
        return self.norm(tokens) * (1 + scale[:, None]) + shift[:, None]


class AdaLNDecoder(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.norms = []
        for block in decoder.decoder_layers:
            for name in ("layernorm_before", "layernorm_after"):
                adapter = AdaLNNorm(getattr(block, name))
                setattr(block, name, adapter)
                self.norms.append(adapter)
        decoder.gradient_checkpointing = False

    def forward(self, hidden, restore, condition):
        # 保留原解码层的前向计算，使重建梯度经调制层传回 MLP。
        try:
            for norm in self.norms:
                norm.condition = condition
            return self.decoder(hidden, restore).logits
        finally:
            for norm in self.norms:
                norm.condition = None


class BrainDecoder(nn.Module):
    def __init__(self, dim, mae=None, mask_ratio=0.75):
        super().__init__()
        self.brain = BrainMLP(dim)
        self.clip_head = nn.Linear(512, 512)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.joint = mae is not None
        if self.joint:
            mae.requires_grad_(False)
            self.image_encoder = mae.vit
            self.image_encoder.config.mask_ratio = mask_ratio
            self.decoder = AdaLNDecoder(mae.decoder)
            self.patch = mae.config.patch_size
            self.npatches = (mae.config.image_size // self.patch) ** 2
            self.register_buffer("pixel_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("pixel_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.joint:
            self.image_encoder.eval()
            self.decoder.eval()
        return self

    def clip_features(self, z):
        return F.normalize(self.clip_head(z), dim=-1)

    @torch.no_grad()
    def encode(self, image, noise, ratio):
        config = self.image_encoder.config
        original = config.mask_ratio
        try:
            config.mask_ratio = ratio
            encoded = self.image_encoder(pixel_values=(image - self.pixel_mean) / self.pixel_std,
                                         noise=noise)
        finally:
            config.mask_ratio = original
        if encoded.last_hidden_state.shape[1] != 1 + int(self.npatches * (1 - ratio)):
            raise RuntimeError("可见图块数与遮挡率不匹配，请检查 Transformers 版本")
        return encoded

    def predict(self, z, image, noise, ratio):
        enc = self.encode(image, noise, ratio)
        return self.decoder(enc.last_hidden_state, enc.ids_restore, z), enc.mask


def build_model(dim, seed, device, ratio, warm=False, download=False):
    mae = None if warm else ViTMAEForPreTraining.from_pretrained(
        MAE_ID, local_files_only=not download
    )
    seed_all(seed)
    return BrainDecoder(dim, mae, ratio).to(device)
