"""
Adaptive Instance Normalization (AdaIN) for arbitrary style transfer.

Architecture (Huang & Belongie, 2017):
  - Encoder: VGG19 features up to relu4_1 (frozen)
  - AdaIN: align content features to style feature statistics
  - Decoder: mirror of encoder, trained to reconstruct the stylized image

The decoder is the only trainable component.
After training, any content + any style → stylized image in a single forward pass.
"""

import torch
import torch.nn as nn
import torchvision.models as models


def adaptive_instance_normalization(content_feat, style_feat):
    """
    Adaptive Instance Normalization.
    Aligns the mean and variance of content features to match style features.
    """
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)

    # Normalize content, then apply style statistics
    normalized = (content_feat - content_mean.expand(size)) / (content_std.expand(size) + 1e-5)
    stylized = normalized * style_std.expand(size) + style_mean.expand(size)
    return stylized


def calc_mean_std(feat, eps=1e-5):
    """Calculate channel-wise mean and standard deviation."""
    b, c = feat.size()[:2]
    feat_flat = feat.view(b, c, -1)
    feat_mean = feat_flat.mean(dim=2).view(b, c, 1, 1)
    feat_std = (feat_flat.var(dim=2) + eps).sqrt().view(b, c, 1, 1)
    return feat_mean, feat_std


class VGG19Encoder(nn.Module):
    """
    VGG19 encoder up to relu4_1.
    Frozen — not trained during AdaIN training.
    """

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features

        # Split VGG into blocks for multi-scale loss
        self.slice1 = vgg[:2]    # relu1_1
        self.slice2 = vgg[2:7]   # relu2_1
        self.slice3 = vgg[7:12]  # relu3_1
        self.slice4 = vgg[12:21] # relu4_1

        # Freeze all parameters
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x, return_intermediate=False):
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)

        if return_intermediate:
            return h1, h2, h3, h4
        return h4


class AdaINDecoder(nn.Module):
    """
    Decoder that mirrors the VGG encoder structure.
    Converts relu4_1 features back to an RGB image.
    This is the only trainable part.
    """

    def __init__(self):
        super().__init__()

        self.decoder = nn.Sequential(
            # From relu4_1 (512 channels)
            nn.Conv2d(512, 256, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),

            nn.Conv2d(256, 256, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),

            nn.Conv2d(128, 128, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),

            nn.Conv2d(64, 64, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 3, padding=1, padding_mode="reflect"),
        )

        # Initialize weights
        for m in self.decoder:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.decoder(x)


class AdaINStyleTransfer(nn.Module):
    """
    Complete AdaIN style transfer model.

    Forward pass:
      1. Encode content → content features (relu4_1)
      2. Encode style → style features (relu4_1)
      3. AdaIN: align content features to style statistics
      4. Decode → stylized image

    Only the decoder is trained.
    """

    def __init__(self):
        super().__init__()
        self.encoder = VGG19Encoder()
        self.decoder = AdaINDecoder()

    def encode(self, x, return_intermediate=False):
        return self.encoder(x, return_intermediate)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, content, style, alpha=1.0):
        """
        Args:
            content: content image tensor [B, 3, H, W]
            style: style image tensor [B, 3, H, W]
            alpha: style strength (0 = content, 1 = fully stylized)
        """
        content_feat = self.encoder(content)
        style_feat = self.encoder(style)

        # AdaIN
        adain_feat = adaptive_instance_normalization(content_feat, style_feat)

        # Blend with content features for style strength control
        if alpha < 1.0:
            adain_feat = alpha * adain_feat + (1 - alpha) * content_feat

        # Decode
        stylized = self.decoder(adain_feat)
        return stylized

    def compute_losses(self, content, style, stylized, content_weight=1.0, style_weight=10.0):
        """
        Compute content and style losses for training.

        Content loss: MSE between content features and stylized features at relu4_1
        Style loss: MSE between style statistics and stylized statistics at multiple layers
        """
        # Get multi-scale features
        content_feats = self.encoder(content, return_intermediate=True)
        style_feats = self.encoder(style, return_intermediate=True)
        stylized_feats = self.encoder(stylized, return_intermediate=True)

        # Content loss — at relu4_1 only
        content_loss = nn.functional.mse_loss(stylized_feats[-1], content_feats[-1])

        # Style loss — mean + std at all 4 layers
        style_loss = torch.tensor(0.0, device=content.device)
        for sf, stf in zip(style_feats, stylized_feats):
            s_mean, s_std = calc_mean_std(sf)
            st_mean, st_std = calc_mean_std(stf)
            style_loss += nn.functional.mse_loss(st_mean, s_mean)
            style_loss += nn.functional.mse_loss(st_std, s_std)

        total = content_weight * content_loss + style_weight * style_loss
        return total, content_loss.item(), style_loss.item()


def save_adain_model(model: AdaINStyleTransfer, save_path: str):
    """Save only the decoder (encoder is fixed VGG19)."""
    torch.save({
        "decoder_state_dict": model.decoder.state_dict(),
    }, save_path)


def load_adain_model(save_path: str, device: torch.device) -> AdaINStyleTransfer:
    """Load a trained AdaIN model."""
    model = AdaINStyleTransfer()
    checkpoint = torch.load(save_path, map_location=device, weights_only=True)
    model.decoder.load_state_dict(checkpoint["decoder_state_dict"])
    model = model.to(device).eval()
    return model
