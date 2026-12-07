from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dataset import IMAGE_SIZE
from model import OutfitCNN, ResNetFeatures


DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


@dataclass(frozen=True)
class Experiment:
    backbone: str = "cnn"
    kernels: tuple = (3, 3, 3, 3)
    depths: tuple = (1, 1, 1, 1)
    widths: tuple = (32, 64, 128, 256)
    batch_norm: bool = False
    residual: bool = False
    image_size: int = IMAGE_SIZE
    keep_aspect: bool = False
    optimizer: str = "adam"
    learning_rate: float = 0.001
    augment: bool = False
    dropout: float = 0.0
    weight_decay: float = 0.0
    balance: str = ""
    score_weight: float = 1.0
    pretrained: bool = False
    frozen: bool = False
    tune_blocks: int = 0
    local_pool: bool = False
    reconstruction: str = ""
    mask_ratio: float | None = None
    curriculum: str = ""


class FashionResNet(nn.Module):
    def __init__(self, *, pretrained, frozen, local_pool, dropout):
        super().__init__()
        self.features = ResNetFeatures(pretrained)
        self.frozen = frozen
        self.local_pool = local_pool
        if frozen:
            self.features.requires_grad_(False)
            self.features.eval()
        self.projection = nn.Linear(512 + (128 * 4 if local_pool else 0), 256)
        self.dropout = nn.Dropout(dropout)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.features.eval()
        return self

    def forward(self, images):
        if self.local_pool:
            middle, final = self.features.spatial(images)
            local = F.adaptive_avg_pool2d(middle, (2, 2)).flatten(1)
            overall = F.adaptive_avg_pool2d(final, 1).flatten(1)
            features = torch.cat((overall, local), dim=1)
            return self.dropout(self.projection(features))
        return self.dropout(self.projection(self.features(images)).relu())


class FashionDINO(nn.Module):
    def __init__(self, *, pretrained, tune_blocks, dropout):
        super().__init__()
        self.features = torch.hub.load(
            f"facebookresearch/dinov2:{DINO_REVISION}", "dinov2_vits14",
            pretrained=pretrained, trust_repo=True, skip_validation=True,
        )
        self.features.requires_grad_(False)
        self.tune_blocks = tune_blocks
        if tune_blocks:
            self.features.blocks[-tune_blocks:].requires_grad_(True)
            self.features.norm.requires_grad_(True)
        self.projection = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(dropout))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        if self.tune_blocks and mode:
            self.features.blocks[-self.tune_blocks:].train()
        return self

    def forward(self, images):
        tokens = self.features.forward_features((images - self.mean) / self.std)
        features = torch.cat((tokens["x_norm_clstoken"], tokens["x_norm_patchtokens"].mean(dim=1)), dim=1)
        return self.projection(features)


class ReconstructionModel(OutfitCNN):
    def __init__(self, backbone, kind):
        super().__init__(3, backbone=backbone)
        self.kind = kind
        if kind == "vae":
            self.log_variance = nn.Linear(256, 256)
        self.decoder = nn.Sequential(
            nn.Linear(256, 64 * 8 * 8),
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(24, 12, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(12, 3, 4, stride=2, padding=1),
        )

    def supervised_with_reconstruction(self, images, generator, beta):
        mean = self.backbone(images)
        logits, score = self.predict(mean)
        latent = mean
        losses = {}
        if self.kind == "vae":
            mean = mean.float()
            log_variance = self.log_variance(mean).float().clamp(-8, 8)
            noise = torch.randn(mean.shape, device=mean.device, generator=generator)
            latent = mean + (0.5 * log_variance).exp() * noise
            losses["kl"] = beta * 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
        losses["reconstruction"] = 0.15 * F.l1_loss(self.decoder(latent).float().sigmoid(), images)
        return logits, score, losses


def pixel_decoder():
    return nn.Sequential(nn.Conv2d(512, 3 * 32**2, 1), nn.PixelShuffle(32))


def reconstruction_batch(model, images, *, decoder, ratio, generator, fill):
    mask = None
    corrupted = images
    if ratio:
        tiles = images.shape[-1] // 16
        masked_count = round(tiles**2 * ratio)
        scores = torch.rand((len(images), tiles**2), device=images.device, generator=generator)
        indices = scores.topk(masked_count, dim=1).indices
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
        mask = mask.reshape(len(images), 1, tiles, tiles).repeat_interleave(16, 2).repeat_interleave(16, 3)
        corrupted = torch.where(mask, fill, images).contiguous(memory_format=torch.channels_last)
    _, features = model.backbone.features.spatial(corrupted)
    errors = (decoder(features).float().sigmoid() - images).abs()
    loss = errors.mean() if mask is None else (errors * mask).mean() / (masked_count / tiles**2)
    return None, None, {"reconstruction": loss}


def build_model(config, *, initialize=True):
    if config.backbone == "dinov2":
        backbone = FashionDINO(
            pretrained=initialize and config.pretrained, tune_blocks=config.tune_blocks, dropout=config.dropout,
        )
        return OutfitCNN(3, backbone=backbone)

    if config.backbone == "resnet18":
        backbone = FashionResNet(
            pretrained=initialize and config.pretrained, frozen=config.frozen,
            local_pool=config.local_pool, dropout=config.dropout,
        )
        if config.reconstruction:
            return ReconstructionModel(backbone, config.reconstruction)
        return OutfitCNN(3, backbone=backbone)

    if config.backbone == "mlp":
        backbone = nn.Sequential(
            nn.Flatten(1), nn.Linear(3 * config.image_size**2, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        return OutfitCNN(3, backbone=backbone)

    model = OutfitCNN(
        3, stage_depths=config.depths, stage_kernels=config.kernels, widths=config.widths,
        batch_norm=config.batch_norm, residual=config.residual,
    )
    if config.dropout:
        model.backbone.append(nn.Dropout(config.dropout))
    return model


def inference_macs(model, image_size):
    def count(module, _args, output):
        if isinstance(module, nn.Linear):
            terms.append(output.numel() * module.in_features)
        else:
            terms.append(output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1])

    terms = []
    hooks = [
        module.register_forward_hook(count) for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]
    try:
        model.eval()
        with torch.inference_mode():
            model(torch.zeros((1, 3, image_size, image_size)))
    finally:
        for hook in hooks:
            hook.remove()
    if isinstance(model.backbone, FashionDINO):
        encoder = model.backbone.features
        sequence_length = (image_size // 14)**2 + 1
        terms.append(2 * sequence_length**2 * encoder.embed_dim * len(encoder.blocks))
    return sum(terms)
