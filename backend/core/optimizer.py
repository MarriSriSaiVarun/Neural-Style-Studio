import torch
import torch.optim as optim
from typing import Callable, Optional, List

from core.losses import ContentLoss, StyleLoss, TotalVariationLoss

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from config import Config

import logging
logger = logging.getLogger(__name__)


def run_style_transfer(
    model: torch.nn.Sequential,
    content_losses: List[ContentLoss],
    style_losses: List[StyleLoss],
    input_img: torch.Tensor,
    num_iterations: int = Config.DEFAULT_NUM_ITERATIONS,
    style_weight: float = Config.DEFAULT_STYLE_WEIGHT,
    content_weight: float = Config.DEFAULT_CONTENT_WEIGHT,
    tv_weight: float = Config.DEFAULT_TV_WEIGHT,
    style_layer_weights: Optional[dict] = None,
    progress_callback: Optional[Callable] = None,
) -> torch.Tensor:
    input_img.requires_grad_(True)
    model.requires_grad_(False)

    optimizer = optim.LBFGS([input_img], max_iter=8, line_search_fn="strong_wolfe")
    tv_loss_fn = TotalVariationLoss()
    style_layer_weights = style_layer_weights or Config.STYLE_LAYER_WEIGHTS

    iteration = [0]
    layer_names = list(Config.STYLE_LAYER_WEIGHTS.keys())

    # Early stopping state
    prev_loss = float('inf')
    stall_count = 0
    STALL_THRESHOLD = 1e-4  # relative change threshold
    STALL_PATIENCE = 15     # stop after this many stalled steps

    while iteration[0] < num_iterations:

        current_loss = [0.0]

        def closure():
            with torch.no_grad():
                input_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(input_img)

            c_loss = sum(cl.loss for cl in content_losses)

            s_loss = torch.tensor(0.0, device=input_img.device)
            for sl, name in zip(style_losses, layer_names):
                weight = style_layer_weights.get(name, 1.0)
                s_loss = s_loss + sl.loss * weight

            tv_loss = tv_loss_fn.compute(input_img)

            total = (content_weight * c_loss
                     + style_weight * s_loss
                     + tv_weight * tv_loss)
            total.backward()

            current_loss[0] = total.item()

            iteration[0] += 1
            if progress_callback and (iteration[0] <= 5 or iteration[0] % 10 == 0):
                progress_callback(iteration[0], num_iterations, {
                    "content": c_loss.item(),
                    "style": s_loss.item(),
                    "tv": tv_loss.item(),
                    "total": total.item(),
                })

            return total

        optimizer.step(closure)

        # Early stopping check
        loss_val = current_loss[0]
        if prev_loss > 0:
            relative_change = abs(prev_loss - loss_val) / prev_loss
            if relative_change < STALL_THRESHOLD:
                stall_count += 1
                if stall_count >= STALL_PATIENCE:
                    logger.info(
                        f"Early stopping at iteration {iteration[0]}/{num_iterations} "
                        f"(loss converged, relative change < {STALL_THRESHOLD})"
                    )
                    if progress_callback:
                        progress_callback(num_iterations, num_iterations, {
                            "phase": "converged",
                            "total": loss_val,
                        })
                    break
            else:
                stall_count = 0
        prev_loss = loss_val

    with torch.no_grad():
        input_img.clamp_(0, 1)

    return input_img.detach()
