"""
AdaIN fast inference — single forward pass style transfer.

Uses a trained AdaIN decoder for near-instant stylization.
Falls back to Gatys method if no trained model is available.
"""

import torch
import logging
from pathlib import Path
from typing import Optional, Callable

from core.device import DEVICE
from core.image_utils import load_image, save_result
from core.color import apply_color_preservation

import numpy as np
from PIL import Image, ImageOps

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config

logger = logging.getLogger(__name__)

# Cached AdaIN model (loaded once)
_adain_model = None


def _get_adain_model():
    """Load the AdaIN model (singleton)."""
    global _adain_model
    if _adain_model is not None:
        return _adain_model

    model_path = Path(Config.ADAIN_MODEL_PATH)
    if not model_path.exists():
        logger.warning(f"AdaIN model not found at {model_path}")
        return None

    # Import here to avoid circular imports at module load time
    from training.adain.model import load_adain_model

    logger.info(f"Loading AdaIN model from {model_path}...")
    _adain_model = load_adain_model(str(model_path), DEVICE)
    logger.info("AdaIN model loaded successfully")
    return _adain_model


def is_adain_available() -> bool:
    """Check if a trained AdaIN model is available."""
    return Path(Config.ADAIN_MODEL_PATH).exists()


@torch.no_grad()
def execute_adain_transfer(
    content_path: str,
    style_path: str,
    output_path: str,
    image_size: int = 512,
    alpha: float = 1.0,
    preserve_color: bool = False,
    progress_callback: Optional[Callable] = None,
) -> str:
    """
    Run style transfer using the trained AdaIN model.
    Returns in ~1 second instead of minutes.
    """
    model = _get_adain_model()
    if model is None:
        raise RuntimeError(
            "AdaIN model not available. Train it first with:\n"
            "  python -m training.adain.train --content-dir ... --style-dir ..."
        )

    if progress_callback:
        progress_callback(0, 1, {"phase": "loading"})

    # Load images
    content_img = load_image(content_path, max_size=image_size)
    style_img = load_image(style_path, max_size=image_size, shape=content_img.shape[2:])

    original_content_np = None
    if preserve_color:
        original_pil = ImageOps.exif_transpose(
            Image.open(content_path)
        ).convert("RGB")
        original_pil = original_pil.resize(
            (content_img.shape[3], content_img.shape[2]), Image.LANCZOS
        )
        original_content_np = np.array(original_pil).astype(np.float32) / 255.0

    if progress_callback:
        progress_callback(0, 1, {"phase": "stylizing"})

    # Single forward pass
    result = model(content_img, style_img, alpha=alpha)
    result = torch.clamp(result, 0, 1)

    if progress_callback:
        progress_callback(1, 1, {"phase": "saving", "total": 0.0})

    # Save result
    if preserve_color and original_content_np is not None:
        from core.image_utils import tensor_to_image
        result_pil = tensor_to_image(result)
        result_np = np.array(result_pil).astype(np.float32) / 255.0
        preserved = apply_color_preservation(result_np, original_content_np)
        preserved_uint8 = (preserved * 255).astype(np.uint8)
        preserved_pil = Image.fromarray(preserved_uint8)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        preserved_pil.save(output_path, "PNG", quality=95)
        output_path = str(Path(output_path).resolve())
    else:
        output_path = save_result(result, output_path)

    # Cleanup
    del content_img, style_img, result
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_path
