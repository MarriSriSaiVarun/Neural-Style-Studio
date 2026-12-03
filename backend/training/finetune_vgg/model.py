"""
VGG19 fine-tuned for art style classification.

Architecture:
  - VGG19 feature extractor (pretrained on ImageNet)
  - Freeze early layers (conv1-conv3), fine-tune conv4-conv5
  - Replace classifier with lightweight art-style classification head
  - After training, the fine-tuned features are used in the Gatys pipeline
    for better artistic feature extraction.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class VGG19ArtClassifier(nn.Module):
    """VGG19 with art style classification head for fine-tuning."""

    def __init__(self, num_classes: int, freeze_until: str = "conv3"):
        super().__init__()

        # Load pretrained VGG19
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        self.features = vgg.features

        # Freeze early layers
        freeze_map = {
            "conv1": 4,    # freeze through pool1
            "conv2": 9,    # freeze through pool2
            "conv3": 18,   # freeze through pool3
            "conv4": 27,   # freeze through pool4
        }
        freeze_idx = freeze_map.get(freeze_until, 18)

        for i, layer in enumerate(self.features):
            if i < freeze_idx:
                for param in layer.parameters():
                    param.requires_grad = False

        # Adaptive pooling to fixed size
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))

        # Lightweight classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

        # Initialize classifier weights
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x

    def get_features(self):
        """Return the fine-tuned feature extractor for use in Gatys pipeline."""
        return self.features


def save_finetuned_features(model: VGG19ArtClassifier, save_path: str):
    """Save only the fine-tuned VGG19 features (not the classifier head)."""
    torch.save({
        "features_state_dict": model.features.state_dict(),
        "num_classes": model.classifier[-1].out_features,
    }, save_path)


def load_finetuned_features(save_path: str, device: torch.device) -> nn.Sequential:
    """Load fine-tuned VGG19 features for use in the Gatys pipeline."""
    checkpoint = torch.load(save_path, map_location=device, weights_only=True)

    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
    features = vgg.features
    features.load_state_dict(checkpoint["features_state_dict"])
    features = features.to(device).eval()

    for param in features.parameters():
        param.requires_grad_(False)

    return features
