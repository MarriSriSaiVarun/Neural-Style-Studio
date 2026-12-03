import torch
from torchvision import transforms
from PIL import Image, ImageOps
from pathlib import Path
from typing import Optional, Tuple

from core.device import DEVICE


def load_image(
    path: str,
    max_size: int = 512,
    shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")

    if shape is not None:
        size = shape
    else:
        w, h = image.size
        scale = max_size / max(w, h)
        size = (int(h * scale), int(w * scale))

    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
    ])

    tensor = transform(image).unsqueeze(0).to(DEVICE)
    return tensor


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    image = tensor.cpu().clone().detach()
    image = image.squeeze(0)
    image = torch.clamp(image, 0, 1)
    image = transforms.ToPILImage()(image)
    return image


def save_result(tensor: torch.Tensor, output_path: str) -> str:
    image = tensor_to_image(tensor)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, "PNG", quality=95)
    return str(Path(output_path).resolve())


def validate_image_file(file_path: str) -> bool:
    try:
        img = Image.open(file_path)
        img.verify()
        return True
    except Exception:
        return False
