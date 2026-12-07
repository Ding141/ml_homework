import torch
from torch import nn
from torch.nn import functional as F

from settings import EXPERIMENTS, IMAGE_SIZE, STYLES, Experiment
from vit import ViTFeatures


DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


class ResNetFeatures(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        self.encoder = resnet18(weights=weights if pretrained else None)
        self.encoder.fc = nn.Identity()
        normalization = weights.transforms()
        self.register_buffer("mean", torch.tensor(normalization.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(normalization.std).view(1, 3, 1, 1))

    def forward(self, images):
        return self.encoder((images - self.mean) / self.std)

    def spatial(self, images):
        net = self.encoder
        features = (images - self.mean) / self.std
        features = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(features)))))
        middle = net.layer2(features)
        return middle, net.layer4(net.layer3(middle))


def resnet18_backbone(*, pretrained=False):
    return nn.Sequential(ResNetFeatures(pretrained), nn.Linear(512, 256), nn.ReLU())


def convolution(input_channels, output_channels, kernel, batch_norm):
    layers = [nn.Conv2d(
        input_channels, output_channels, kernel, padding=kernel // 2, bias=not batch_norm,
    )]
    if batch_norm:
        layers.append(nn.BatchNorm2d(output_channels))
    return layers


class ResidualPair(nn.Sequential):
    def __init__(self, channels, kernel, batch_norm):
        super().__init__(
            *convolution(channels, channels, kernel, batch_norm), nn.ReLU(),
            *convolution(channels, channels, kernel, batch_norm),
        )

    def forward(self, inputs):
        return (inputs + super().forward(inputs)).relu()


class OutfitModel(nn.Module):
    def __init__(self, experiment, *, stem_kernel=3, stage_depths=(1, 1, 1, 1),
                 stage_kernels=None, widths=(32, 64, 128, 256), batch_norm=False,
                 residual=False, backbone=None):
        super().__init__()
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment}")
        self.experiment = experiment

        if backbone is None:
            layers = []
            channels = (3, *widths)
            kernels = stage_kernels if stage_kernels is not None else (stem_kernel, 3, 3, 3)
            for input_channels, output_channels, depth, kernel in zip(
                channels[:-1], channels[1:], stage_depths, kernels, strict=True
            ):
                layers.extend((*convolution(input_channels, output_channels, kernel, batch_norm), nn.ReLU()))
                repeat_kernel = kernel if stage_kernels is not None else 3
                repeats = depth - 1
                if residual:
                    layers.extend(ResidualPair(output_channels, repeat_kernel, batch_norm) for _ in range(repeats // 2))
                    repeats %= 2
                for _ in range(repeats):
                    layers.extend((*convolution(output_channels, output_channels, repeat_kernel, batch_norm), nn.ReLU()))
                layers.append(nn.MaxPool2d(kernel_size=2))
            layers.extend((nn.AdaptiveAvgPool2d(1), nn.Flatten(1)))
            if widths[-1] != 256:
                layers.extend((nn.Linear(widths[-1], 256), nn.ReLU()))
            backbone = nn.Sequential(*layers)
        self.backbone = backbone

        self.style_features = self.style_output = None
        self.score_features = self.score_output = None
        if experiment != 2:
            self.style_features = nn.Sequential(nn.Linear(256, 64), nn.ReLU())
            self.style_output = nn.Linear(128 if experiment == 5 else 64, len(STYLES))
        if experiment != 1:
            self.score_features = nn.Sequential(nn.Linear(256, 64), nn.ReLU())
            self.score_output = nn.Linear(128 if experiment == 4 else 64, 1)

    def forward(self, images):
        return self.predict(self.backbone(images))

    def predict(self, features):
        style = self.style_features(features) if self.style_features is not None else None
        score = self.score_features(features) if self.score_features is not None else None

        if self.experiment == 4:
            score = torch.cat((score, style), dim=1)
        elif self.experiment == 5:
            style = torch.cat((style, score), dim=1)

        logits = self.style_output(style) if self.style_output is not None else None
        normalized_score = None
        if self.score_output is not None:
            normalized_score = self.score_output(score).squeeze(1).float().sigmoid()
        return logits, normalized_score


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


class ReconstructionModel(OutfitModel):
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
    if config.backbone == "vit_tiny":
        backbone = ViTFeatures(
            image_size=config.image_size, pretrained=initialize and config.pretrained,
            frozen=config.frozen, dropout=config.dropout,
        )
        return OutfitModel(3, backbone=backbone)

    if config.backbone == "dinov2":
        backbone = FashionDINO(
            pretrained=initialize and config.pretrained, tune_blocks=config.tune_blocks, dropout=config.dropout,
        )
        return OutfitModel(3, backbone=backbone)

    if config.backbone == "resnet18":
        backbone = FashionResNet(
            pretrained=initialize and config.pretrained, frozen=config.frozen,
            local_pool=config.local_pool, dropout=config.dropout,
        )
        if config.reconstruction:
            return ReconstructionModel(backbone, config.reconstruction)
        return OutfitModel(3, backbone=backbone)

    if config.backbone == "mlp":
        backbone = nn.Sequential(
            nn.Flatten(1), nn.Linear(3 * config.image_size**2, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        return OutfitModel(3, backbone=backbone)

    model = OutfitModel(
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
    if isinstance(model.backbone, ViTFeatures):
        encoder = model.backbone.features
        length, width = encoder.seq_length, encoder.hidden_dim
        # TorchVision runs the attention projections with functional calls outside the Linear hooks.
        terms.append(len(encoder.encoder.layers) * (4 * length * width**2 + 2 * length**2 * width))
    return sum(terms)


def model_for_checkpoint(checkpoint):
    experiment = checkpoint["experiment"]
    if experiment not in (3, 4, 5) or tuple(checkpoint["styles"]) != STYLES:
        raise ValueError("The demo requires a compatible two-task checkpoint")
    image_size = checkpoint["image_size"]
    if "fashion10k_config" in checkpoint:
        config = Experiment(**checkpoint["fashion10k_config"])
        if (config.image_size, config.keep_aspect) != (image_size, checkpoint.get("keep_aspect", False)):
            raise ValueError("Checkpoint preprocessing metadata disagrees with the model configuration")
        return build_model(config, initialize=False)
    if image_size != IMAGE_SIZE:
        raise ValueError("The demo requires a compatible image size for a legacy checkpoint")

    variant = checkpoint.get("variant")
    if variant is None:
        model = OutfitModel(experiment)
        if checkpoint.get("backbone") == "resnet18":
            model.backbone = resnet18_backbone()
        return model

    # Older improvement checkpoints use the original backbone state-dict layout.
    regularized = {"regularized", "balanced", "resnet_scratch", "resnet_imagenet", "resnet_score4"}
    if variant not in regularized | {"baseline", "kernel5", "deep7"}:
        raise ValueError(f"Unknown checkpoint variant: {variant}")
    model = OutfitModel(
        3, stem_kernel=5 if variant == "kernel5" else 3,
        stage_depths=(1, 2, 2, 2) if variant == "deep7" else (1, 1, 1, 1),
    )
    if variant.startswith("resnet_"):
        model.backbone = resnet18_backbone()
    if variant in regularized:
        model.backbone.append(nn.Dropout(0.25))
    return model


OutfitCNN = OutfitModel
