import torch
import torch.nn as nn
import torchvision.models as models
from typing import List, Tuple, Dict, Optional

from core.losses import ContentLoss, StyleLoss
from core.device import DEVICE

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from config import Config

import logging
logger = logging.getLogger(__name__)

VGG19_LAYER_MAP: Dict[int, str] = {
    0: "conv1_1", 1: "relu1_1", 2: "conv1_2", 3: "relu1_2", 4: "pool1",
    5: "conv2_1", 6: "relu2_1", 7: "conv2_2", 8: "relu2_2", 9: "pool2",
    10: "conv3_1", 11: "relu3_1", 12: "conv3_2", 13: "relu3_2",
    14: "conv3_3", 15: "relu3_3", 16: "conv3_4", 17: "relu3_4", 18: "pool3",
    19: "conv4_1", 20: "relu4_1", 21: "conv4_2", 22: "relu4_2",
    23: "conv4_3", 24: "relu4_3", 25: "conv4_4", 26: "relu4_4", 27: "pool4",
    28: "conv5_1", 29: "relu5_1", 30: "conv5_2", 31: "relu5_2",
    32: "conv5_3", 33: "relu5_3", 34: "conv5_4", 35: "relu5_4", 36: "pool5",
}

# Module-level VGG19 singleton — loaded once, reused across all requests
_vgg19_cache = None
_vgg19_finetuned_cache = None


def _get_vgg19_features(use_finetuned: bool = False):
    """
    Get VGG19 features. If use_finetuned=True and a fine-tuned checkpoint exists,
    loads the art-trained version for better artistic feature extraction.
    """
    global _vgg19_cache, _vgg19_finetuned_cache

    if use_finetuned:
        if _vgg19_finetuned_cache is not None:
            return _vgg19_finetuned_cache

        # NOTE: EfficientNet-B3 classifier is NOT used here — it's a different
        # architecture and cannot replace VGG19 in the Gatys pipeline.
        # Use the /api/classify endpoint for art style classification instead.

        finetuned_path = Config.FINETUNED_VGG_PATH
        if finetuned_path.exists():
            logger.info(f"Loading fine-tuned VGG19 from {finetuned_path}...")
            from training.finetune_vgg.model import load_finetuned_features
            cnn = load_finetuned_features(str(finetuned_path), DEVICE)
            _vgg19_finetuned_cache = cnn
            logger.info("Fine-tuned VGG19 cached successfully")
            return _vgg19_finetuned_cache
        else:
            logger.info("Fine-tuned VGG19 not found, falling back to pretrained")

    if _vgg19_cache is not None:
        return _vgg19_cache

    logger.info("Loading VGG19 pretrained weights (one-time)...")
    cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(DEVICE).eval()
    for param in cnn.parameters():
        param.requires_grad_(False)

    _vgg19_cache = cnn
    logger.info("VGG19 cached successfully")
    return _vgg19_cache


class Normalization(nn.Module):
    def __init__(self):
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE).view(-1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE).view(-1, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.mean) / self.std


def build_style_model(
    content_img: torch.Tensor,
    style_img: torch.Tensor,
    content_layers: Optional[List[str]] = None,
    style_layers: Optional[List[str]] = None,
    use_finetuned: bool = False,
) -> Tuple[nn.Sequential, List[ContentLoss], List[StyleLoss]]:
    content_layers = content_layers or Config.CONTENT_LAYERS
    style_layers = style_layers or Config.STYLE_LAYERS

    cnn = _get_vgg19_features(use_finetuned=use_finetuned)

    normalization = Normalization().to(DEVICE)
    model = nn.Sequential(normalization)

    content_losses = []
    style_losses = []
    last_needed_idx = 0

    for idx, layer in enumerate(cnn.children()):
        name = VGG19_LAYER_MAP.get(idx, f"layer_{idx}")

        if isinstance(layer, nn.MaxPool2d):
            layer = nn.AvgPool2d(
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
            )
        elif isinstance(layer, nn.ReLU):
            layer = nn.ReLU(inplace=False)

        model.add_module(name, layer)

        if name in content_layers:
            with torch.no_grad():
                target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f"content_loss_{name}", content_loss)
            content_losses.append(content_loss)
            last_needed_idx = len(model) - 1

        if name in style_layers:
            with torch.no_grad():
                target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f"style_loss_{name}", style_loss)
            style_losses.append(style_loss)
            last_needed_idx = len(model) - 1

    model = model[:last_needed_idx + 1]

    return model, content_losses, style_losses
