"""
Train AdaIN decoder for arbitrary style transfer.

The encoder (VGG19) is frozen. Only the decoder is trained.
Training uses content images (COCO) paired with random style images (WikiArt).

Usage:
  cd backend
  python -m training.adain.train \
    --content-dir training/data/coco_val2017 \
    --style-dir training/data/wikiart \
    --epochs 20 \
    --batch-size 8 \
    --lr 1e-4 \
    --output training/checkpoints/adain_decoder.pth
"""

import argparse
import gc
import logging
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from training.dataset import ContentStyleDataset
from training.adain.model import AdaINStyleTransfer, save_adain_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def train_epoch(model, loader, optimizer, device, epoch, content_weight, style_weight,
                checkpoint_path=None):
    model.decoder.train()
    model.encoder.eval()

    total_loss = 0
    total_c_loss = 0
    total_s_loss = 0
    count = 0

    for batch_idx, (content, style) in enumerate(loader):
        content = content.to(device)
        style = style.to(device)

        optimizer.zero_grad()

        # Forward pass
        stylized = model(content, style)
        stylized = torch.clamp(stylized, 0, 1)

        # Compute losses
        loss, c_loss, s_loss = model.compute_losses(
            content, style, stylized,
            content_weight=content_weight,
            style_weight=style_weight,
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_c_loss += c_loss
        total_s_loss += s_loss
        count += 1

        if (batch_idx + 1) % 20 == 0:
            logger.info(
                f"  Epoch {epoch} [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f} "
                f"Content: {c_loss:.4f} Style: {s_loss:.4f}"
            )

        # Periodic memory cleanup and mid-epoch checkpoint
        if (batch_idx + 1) % 100 == 0:
            gc.collect()

        if checkpoint_path and (batch_idx + 1) % 500 == 0:
            mid_path = Path(checkpoint_path).with_suffix(".mid.pth")
            torch.save({
                "epoch": epoch,
                "batch_idx": batch_idx + 1,
                "decoder_state_dict": model.decoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": total_loss / count,
            }, str(mid_path))
            logger.info(f"  Mid-epoch checkpoint saved ({batch_idx + 1}/{len(loader)})")

    return total_loss / count, total_c_loss / count, total_s_loss / count


@torch.no_grad()
def validate(model, loader, device, content_weight, style_weight, max_batches=50):
    model.eval()
    total_loss = 0
    count = 0

    for batch_idx, (content, style) in enumerate(loader):
        if batch_idx >= max_batches:
            break

        content = content.to(device)
        style = style.to(device)

        stylized = model(content, style)
        stylized = torch.clamp(stylized, 0, 1)

        loss, _, _ = model.compute_losses(
            content, style, stylized,
            content_weight=content_weight,
            style_weight=style_weight,
        )

        total_loss += loss.item()
        count += 1

    return total_loss / max(count, 1)


def save_sample_outputs(model, loader, device, output_dir, epoch, num_samples=4):
    """Save sample stylized images for visual inspection during training."""
    from torchvision.utils import save_image

    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    content_batch, style_batch = next(iter(loader))
    content_batch = content_batch[:num_samples].to(device)
    style_batch = style_batch[:num_samples].to(device)

    with torch.no_grad():
        stylized = model(content_batch, style_batch)
        stylized = torch.clamp(stylized, 0, 1)

    # Save grid: content | style | stylized
    grid = torch.cat([content_batch, style_batch, stylized], dim=0)
    save_image(grid, str(output_dir / f"samples_epoch_{epoch:03d}.png"), nrow=num_samples, padding=2)


def main():
    parser = argparse.ArgumentParser(description="Train AdaIN decoder")
    parser.add_argument("--content-dir", type=str, required=True,
                        help="Path to content images (e.g., COCO val2017)")
    parser.add_argument("--style-dir", type=str, required=True,
                        help="Path to style images (e.g., WikiArt)")
    parser.add_argument("--output", type=str, default="training/checkpoints/adain_decoder.pth",
                        help="Output path for trained decoder")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-decay", type=float, default=5e-5,
                        help="Learning rate decay per iteration")
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=10.0)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--max-content", type=int, default=None,
                        help="Max content images to use")
    parser.add_argument("--max-style", type=int, default=None,
                        help="Max style images to use")
    parser.add_argument("--save-samples", action="store_true",
                        help="Save sample outputs during training")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # Dataset
    logger.info(f"Loading content images from {args.content_dir}...")
    logger.info(f"Loading style images from {args.style_dir}...")

    train_dataset = ContentStyleDataset(
        content_dir=args.content_dir,
        style_dir=args.style_dir,
        image_size=args.image_size,
        crop_size=args.image_size,
        max_content=args.max_content,
        max_style=args.max_style,
    )

    logger.info(f"Content images: {len(train_dataset.content_dataset)}")
    logger.info(f"Style images: {len(train_dataset.style_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=0, pin_memory=False, drop_last=True,
    )

    # Model
    model = AdaINStyleTransfer().to(device)

    trainable = sum(p.numel() for p in model.decoder.parameters())
    logger.info(f"Decoder parameters: {trainable:,}")

    # Optimizer
    optimizer = optim.Adam(model.decoder.parameters(), lr=args.lr)

    # Output path (needed for resume auto-detect)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume — try full checkpoint first, then mid-epoch checkpoint
    start_epoch = 1
    resume_path = args.resume
    if not resume_path:
        # Auto-detect: try full checkpoint, then mid-epoch
        full_ckpt = output_path.with_suffix(".full.pth")
        mid_ckpt = output_path.with_suffix(".mid.pth")
        if full_ckpt.exists():
            resume_path = str(full_ckpt)
        elif mid_ckpt.exists():
            resume_path = str(mid_ckpt)

    if resume_path and Path(resume_path).exists():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.decoder.load_state_dict(checkpoint["decoder_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 1)
        # If resuming from mid-epoch, restart that epoch
        if "batch_idx" in checkpoint:
            logger.info(f"Resumed from mid-epoch checkpoint (epoch {start_epoch}, batch {checkpoint['batch_idx']})")
        else:
            start_epoch += 1
            logger.info(f"Resumed from {resume_path} (epoch {start_epoch - 1})")
    best_loss = float("inf")

    logger.info("=" * 60)
    logger.info("Starting AdaIN decoder training...")
    logger.info(f"Content weight: {args.content_weight}, Style weight: {args.style_weight}")
    logger.info("=" * 60)

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        # Adjust learning rate
        lr = args.lr / (1 + args.lr_decay * (epoch - 1) * len(train_loader))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        train_loss, c_loss, s_loss = train_epoch(
            model, train_loader, optimizer, device, epoch,
            args.content_weight, args.style_weight,
            checkpoint_path=str(output_path),
        )

        elapsed = time.time() - start

        logger.info(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) "
            f"| Loss: {train_loss:.4f} "
            f"| Content: {c_loss:.4f} Style: {s_loss:.4f} "
            f"| LR: {lr:.6f}"
        )

        # Save samples
        if args.save_samples:
            sample_dir = output_path.parent / "adain_samples"
            save_sample_outputs(model, train_loader, device, sample_dir, epoch)

        # Save best
        if train_loss < best_loss:
            best_loss = train_loss
            save_adain_model(model, str(output_path))

            # Save full checkpoint for resuming
            torch.save({
                "epoch": epoch,
                "decoder_state_dict": model.decoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": train_loss,
            }, str(output_path.with_suffix(".full.pth")))

            logger.info(f"  -> New best loss: {train_loss:.4f} — saved to {output_path}")

        # Save periodic checkpoint
        if epoch % 5 == 0:
            periodic_path = output_path.parent / f"adain_epoch_{epoch:03d}.pth"
            save_adain_model(model, str(periodic_path))

    logger.info("=" * 60)
    logger.info(f"Training complete! Best loss: {best_loss:.4f}")
    logger.info(f"Decoder saved to: {output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
