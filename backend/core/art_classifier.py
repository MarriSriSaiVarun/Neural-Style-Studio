"""
Art Style Classifier — EfficientNet-B3 trained on WikiArt.

Loads the best checkpoint (60.1% accuracy, 24 classes, Phase 3 epoch 34)
from backend/training/checkpoints/efficientnet_art.pth and provides
a classify_art_style() function for predicting art styles from images.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pathlib import Path
from typing import Optional, Dict, List
import logging

from core.device import DEVICE

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config

logger = logging.getLogger(__name__)

# Singleton cache
_classifier_model = None
_classifier_classes = None


class ArtStyleClassifier(nn.Module):
    """EfficientNet-B3 backbone + art classification head.
    
    Must match the architecture used during training
    (see training/train_art_classifier.py).
    """

    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        in_features = backbone.classifier[1].in_features  # 1536 for B3
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)


# Preprocessing transform (must match training)
_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _load_classifier():
    """Load the trained EfficientNet-B3 classifier (singleton)."""
    global _classifier_model, _classifier_classes

    if _classifier_model is not None:
        return _classifier_model, _classifier_classes

    ckpt_path = Config.EFFICIENTNET_ART_CLASSIFIER_PATH
    if not ckpt_path.exists():
        logger.warning(f"EfficientNet classifier not found at {ckpt_path}")
        return None, None

    logger.info(f"Loading EfficientNet-B3 art classifier from {ckpt_path}...")

    ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)

    classes = ckpt.get("classes", [])
    num_classes = ckpt.get("num_classes", len(classes))
    best_acc = ckpt.get("best_val_acc", 0.0)

    model = ArtStyleClassifier(num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE).eval()

    for param in model.parameters():
        param.requires_grad_(False)

    _classifier_model = model
    _classifier_classes = classes

    logger.info(
        f"EfficientNet-B3 classifier loaded: {num_classes} classes, "
        f"best_val_acc={best_acc:.1f}%, epoch={ckpt.get('epoch', '?')}"
    )

    return _classifier_model, _classifier_classes


def is_classifier_available() -> bool:
    """Check if the trained classifier checkpoint exists."""
    return Config.EFFICIENTNET_ART_CLASSIFIER_PATH.exists()


@torch.no_grad()
def classify_art_style(image_path: str, top_k: int = 5) -> Optional[Dict]:
    """
    Classify an image's art style using the trained EfficientNet-B3 model.

    Args:
        image_path: Path to the image file.
        top_k: Number of top predictions to return.

    Returns:
        Dictionary with predicted style, confidence, and top-k predictions.
        None if classifier is not available.
    """
    model, classes = _load_classifier()
    if model is None:
        return None

    try:
        img = Image.open(image_path).convert("RGB")
        tensor = _transform(img).unsqueeze(0).to(DEVICE)

        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

        top_values, top_indices = probs.topk(min(top_k, len(classes)))

        predictions = []
        for prob, idx in zip(top_values, top_indices):
            style_name = classes[idx.item()] if idx.item() < len(classes) else f"class_{idx.item()}"
            predictions.append({
                "style": style_name,
                "confidence": round(prob.item() * 100, 1),
            })

        return {
            "predicted_style": predictions[0]["style"],
            "confidence": predictions[0]["confidence"],
            "top_predictions": predictions,
            "num_classes": len(classes),
        }

    except Exception as e:
        logger.error(f"Classification failed: {e}")
        return {"error": str(e)}
