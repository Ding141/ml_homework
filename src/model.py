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


class OutfitCNN(nn.Module):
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
            score = cat((score, style), dim=1)
        elif self.experiment == 5:
            style = cat((style, score), dim=1)

        logits = self.style_output(style) if self.style_output is not None else None
        normalized_score = None
        if self.score_output is not None:
            normalized_score = self.score_output(score).squeeze(1).float().sigmoid()
        return logits, normalized_score
