from torch import cat, nn, tensor

from dataset import STYLES


EXPERIMENTS = {
    1: "Style only",
    2: "Score only",
    3: "Shared CNN",
    4: "Style to score",
    5: "Score to style",
}


class ResNetFeatures(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        self.encoder = resnet18(weights=weights if pretrained else None)
        self.encoder.fc = nn.Identity()
        normalization = weights.transforms()
        self.register_buffer("mean", tensor(normalization.mean).view(1, 3, 1, 1))
        self.register_buffer("std", tensor(normalization.std).view(1, 3, 1, 1))

    def forward(self, images):
        return self.encoder((images - self.mean) / self.std)


def resnet18_backbone(*, pretrained=False):
    return nn.Sequential(ResNetFeatures(pretrained), nn.Linear(512, 256), nn.ReLU())


class OutfitCNN(nn.Module):
    def __init__(self, experiment, *, stem_kernel=3, stage_depths=(1, 1, 1, 1)):
        super().__init__()
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment}")
        self.experiment = experiment

        backbone = []
        channels = (3, 32, 64, 128, 256)
        for stage, (input_channels, output_channels, depth) in enumerate(
            zip(channels[:-1], channels[1:], stage_depths, strict=True)
        ):
            kernel = stem_kernel if stage == 0 else 3
            backbone.extend((
                nn.Conv2d(input_channels, output_channels, kernel_size=kernel, padding=kernel // 2),
                nn.ReLU(),
            ))
            for _ in range(depth - 1):
                backbone.extend((nn.Conv2d(output_channels, output_channels, 3, padding=1), nn.ReLU()))
            backbone.append(nn.MaxPool2d(kernel_size=2))
        self.backbone = nn.Sequential(*backbone, nn.AdaptiveAvgPool2d(1), nn.Flatten(1))

        self.style_features = self.style_output = None
        self.score_features = self.score_output = None
        if experiment != 2:
            self.style_features = nn.Sequential(nn.Linear(256, 64), nn.ReLU())
            self.style_output = nn.Linear(128 if experiment == 5 else 64, len(STYLES))
        if experiment != 1:
            self.score_features = nn.Sequential(nn.Linear(256, 64), nn.ReLU())
            self.score_output = nn.Linear(128 if experiment == 4 else 64, 1)

    def forward(self, images):
        features = self.backbone(images)
        style = self.style_features(features) if self.style_features is not None else None
        score = self.score_features(features) if self.score_features is not None else None

        if self.experiment == 4:
            score = cat((score, style), dim=1)
        elif self.experiment == 5:
            style = cat((style, score), dim=1)

        logits = self.style_output(style) if self.style_output is not None else None
        normalized_score = None
        if self.score_output is not None:
            normalized_score = self.score_output(score).squeeze(1).float().sigmoid()
        return logits, normalized_score
