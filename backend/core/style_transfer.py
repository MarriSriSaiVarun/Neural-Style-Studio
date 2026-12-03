import torch
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass, field

from core.device import DEVICE
from core.model import build_style_model
from core.optimizer import run_style_transfer
from core.image_utils import load_image, tensor_to_image, save_result
from core.color import apply_color_preservation

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config


@dataclass
class StyleTransferParams:
    content_path: str
    style_path: str
    output_path: str
    image_size: int = Config.DEFAULT_IMAGE_SIZE
    num_iterations: int = Config.DEFAULT_NUM_ITERATIONS
    style_weight: float = Config.DEFAULT_STYLE_WEIGHT
    content_weight: float = Config.DEFAULT_CONTENT_WEIGHT
    tv_weight: float = Config.DEFAULT_TV_WEIGHT
    preserve_color: bool = False
    style_layer_weights: Optional[Dict[str, float]] = None
    init_method: str = "content"
    method: str = "gatys"  # "gatys" or "adain"
    use_finetuned_vgg: bool = True  # Use fine-tuned VGG19 if available
    style_strength: float = 1.0  # AdaIN alpha (0-1)


def execute_style_transfer(
    params: StyleTransferParams,
    progress_callback: Optional[Callable] = None,
) -> str:
    """Execute style transfer using the specified method."""

    if params.method == "adain":
        return _execute_adain(params, progress_callback)
    else:
        return _execute_gatys(params, progress_callback)


def _execute_adain(
    params: StyleTransferParams,
    progress_callback: Optional[Callable] = None,
) -> str:
    """Fast style transfer using trained AdaIN model."""
    from core.adain_transfer import execute_adain_transfer

    return execute_adain_transfer(
        content_path=params.content_path,
        style_path=params.style_path,
        output_path=params.output_path,
        image_size=params.image_size,
        alpha=params.style_strength,
        preserve_color=params.preserve_color,
        progress_callback=progress_callback,
    )


def _execute_gatys(
    params: StyleTransferParams,
    progress_callback: Optional[Callable] = None,
) -> str:
    """Original optimization-based style transfer (Gatys method)."""
    if progress_callback:
        progress_callback(0, params.num_iterations, {"phase": "loading"})

    content_img = load_image(params.content_path, max_size=params.image_size)
    style_img = load_image(
        params.style_path,
        max_size=params.image_size,
        shape=content_img.shape[2:],
    )

    original_content_np = None
    if params.preserve_color:
        original_pil = ImageOps.exif_transpose(
            Image.open(params.content_path)
        ).convert("RGB")
        original_pil = original_pil.resize(
            (content_img.shape[3], content_img.shape[2]),
            Image.LANCZOS,
        )
        original_content_np = np.array(original_pil).astype(np.float32) / 255.0

    if progress_callback:
        progress_callback(0, params.num_iterations, {"phase": "building_model"})

    model, content_losses, style_losses = build_style_model(
        content_img, style_img,
        use_finetuned=params.use_finetuned_vgg,
    )

    if params.init_method == "content":
        input_img = content_img.clone()
    elif params.init_method == "random":
        input_img = torch.randn_like(content_img).to(DEVICE)
    else:
        input_img = style_img.clone()

    if progress_callback:
        progress_callback(0, params.num_iterations, {"phase": "optimizing"})

    result = run_style_transfer(
        model=model,
        content_losses=content_losses,
        style_losses=style_losses,
        input_img=input_img,
        num_iterations=params.num_iterations,
        style_weight=params.style_weight,
        content_weight=params.content_weight,
        tv_weight=params.tv_weight,
        style_layer_weights=params.style_layer_weights,
        progress_callback=progress_callback,
    )

    if params.preserve_color and original_content_np is not None:
        result_pil = tensor_to_image(result)
        result_np = np.array(result_pil).astype(np.float32) / 255.0
        preserved = apply_color_preservation(result_np, original_content_np)
        preserved_uint8 = (preserved * 255).astype(np.uint8)
        preserved_pil = Image.fromarray(preserved_uint8)
        Path(params.output_path).parent.mkdir(parents=True, exist_ok=True)
        preserved_pil.save(params.output_path, "PNG", quality=95)
        output_path = str(Path(params.output_path).resolve())
    else:
        output_path = save_result(result, params.output_path)

    del content_img, style_img, input_img, result, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_path
