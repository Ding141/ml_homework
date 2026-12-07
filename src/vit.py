from functools import partial

import torch
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer, interpolate_embeddings


DEIT_TINY_URL = "https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth"
DEIT_TINY_WEIGHTS = "DeiT-Tiny ImageNet-1K (deit_tiny_patch16_224-a1311bcf)"


def load_deit_tiny(encoder):
    checkpoint = torch.hub.load_state_dict_from_url(
        DEIT_TINY_URL, map_location="cpu", check_hash=True, weights_only=True, progress=False,
    )
    original = checkpoint["model"]
    weights = {
        "class_token": original["cls_token"],
        "encoder.pos_embedding": original["pos_embed"],
    }

    def copy_layer(destination, source):
        for parameter in ("weight", "bias"):
            weights[f"{destination}.{parameter}"] = original[f"{source}.{parameter}"]

    copy_layer("conv_proj", "patch_embed.proj")
    copy_layer("encoder.ln", "norm")
    for index, (layer_name, _) in enumerate(encoder.encoder.layers.named_children()):
        source = f"blocks.{index}"
        destination = f"encoder.layers.{layer_name}"
        copy_layer(f"{destination}.ln_1", f"{source}.norm1")
        copy_layer(f"{destination}.ln_2", f"{source}.norm2")
        copy_layer(f"{destination}.self_attention.out_proj", f"{source}.attn.proj")
        copy_layer(f"{destination}.mlp.0", f"{source}.mlp.fc1")
        copy_layer(f"{destination}.mlp.3", f"{source}.mlp.fc2")
        for parameter in ("weight", "bias"):
            weights[f"{destination}.self_attention.in_proj_{parameter}"] = original[f"{source}.attn.qkv.{parameter}"]

    weights = interpolate_embeddings(encoder.image_size, encoder.patch_size, weights)
    encoder.load_state_dict(weights, strict=True)


class ViTFeatures(nn.Module):
    def __init__(self, *, image_size, pretrained, frozen, dropout):
        super().__init__()
        self.features = VisionTransformer(
            image_size=image_size, patch_size=16, num_layers=12, num_heads=3,
            hidden_dim=192, mlp_dim=768, dropout=dropout, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        self.features.heads = nn.Identity()
        if pretrained:
            load_deit_tiny(self.features)
        if frozen:
            self.features.requires_grad_(False).eval()
        self.frozen = frozen
        self.projection = nn.Sequential(nn.Linear(192, 256), nn.ReLU(), nn.Dropout(dropout))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.features.eval()
        return self

    def forward(self, images):
        return self.projection(self.features((images - self.mean) / self.std))
