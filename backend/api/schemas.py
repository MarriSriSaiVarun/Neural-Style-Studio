from dataclasses import dataclass, field
from typing import Optional, Dict, List

VALID_INIT_METHODS = {"content", "random", "style"}
VALID_RESOLUTIONS = {256, 512, 768, 1024}
VALID_METHODS = {"gatys", "adain"}


@dataclass
class StyleTransferRequest:
    content_image_id: str
    preset_id: Optional[str] = None
    custom_style_id: Optional[str] = None
    image_size: int = 256
    num_iterations: int = 300
    style_weight: Optional[float] = None
    content_weight: float = 1.0
    tv_weight: Optional[float] = None
    preserve_color: bool = False
    init_method: str = "content"
    style_layer_weights: Optional[Dict[str, float]] = None
    method: str = "gatys"
    style_strength: float = 1.0  # AdaIN alpha (0-1)

    def validate(self) -> List[str]:
        errors = []

        if not self.preset_id and not self.custom_style_id:
            errors.append("Either preset_id or custom_style_id is required")
        if self.preset_id and self.custom_style_id:
            errors.append("Provide only one of preset_id or custom_style_id")
        if self.image_size not in VALID_RESOLUTIONS:
            errors.append(f"image_size must be one of {VALID_RESOLUTIONS}")
        if self.method not in VALID_METHODS:
            errors.append(f"method must be one of {VALID_METHODS}")
        if self.method == "gatys" and not (100 <= self.num_iterations <= 1000):
            errors.append("num_iterations must be between 100 and 1000")
        if self.init_method not in VALID_INIT_METHODS:
            errors.append(f"init_method must be one of {VALID_INIT_METHODS}")
        if self.style_weight is not None and self.style_weight <= 0:
            errors.append("style_weight must be positive")
        if self.content_weight <= 0:
            errors.append("content_weight must be positive")
        if not (0 < self.style_strength <= 1.0):
            errors.append("style_strength must be between 0 and 1")

        return errors
