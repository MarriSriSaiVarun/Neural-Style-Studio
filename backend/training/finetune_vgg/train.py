"""
Fine-tune VGG19 on art style classification.

This trains VGG19's later layers to better recognize artistic features,
then saves the feature extractor for use in the Gatys style transfer pipeline.

Usage:
  cd backend
  python -m training.finetune_vgg.train \
    --data training/data/wikiart \
    --epochs 30 \
    --batch-size 16 \
    --lr 1e-4 \
    --output training/checkpoints/vgg19_art_finetuned.pth
"""

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from training.dataset import WikiArtDataset
from training.finetune_vgg.model import VGG19ArtClassifier, save_finetuned_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                f"  Epoch {epoch} [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f} Acc: {100. * correct / total:.1f}%"
            )

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Fine-tune VGG19 on art styles")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to WikiArt dataset directory")
    parser.add_argument("--output", type=str, default="training/checkpoints/vgg19_art_finetuned.pth",
                        help="Output path for fine-tuned model")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--freeze-until", type=str, default="conv3",
                        choices=["conv1", "conv2", "conv3", "conv4"],
                        help="Freeze VGG layers up to this block")
    parser.add_argument("--patience", type=int, default=8,
                        help="Early stopping patience")
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Dataset
    logger.info(f"Loading WikiArt dataset from {args.data}...")
    train_dataset = WikiArtDataset(args.data, image_size=args.image_size, split="train")
    val_dataset = WikiArtDataset(args.data, image_size=args.image_size, split="val")

    logger.info(f"Classes ({train_dataset.num_classes}): {train_dataset.classes}")
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=2, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=2, pin_memory=True,
    )

    # Model
    model = VGG19ArtClassifier(
        num_classes=train_dataset.num_classes,
        freeze_until=args.freeze_until,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {total_params:,} total, {trainable:,} trainable")

    # Optimizer — only optimize trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    criterion = nn.CrossEntropyLoss()

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Starting VGG19 fine-tuning...")
    logger.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        start = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - start
        lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) "
            f"| Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% "
            f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% "
            f"| LR: {lr:.6f}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_finetuned_features(model, str(output_path))
            logger.info(f"  -> New best! Val Acc: {val_acc:.1f}% — saved to {output_path}")

            # Also save full model for resuming
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "classes": train_dataset.classes,
            }, str(output_path.with_suffix(".full.pth")))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
                break

    logger.info("=" * 60)
    logger.info(f"Training complete! Best Val Acc: {best_val_acc:.1f}%")
    logger.info(f"Fine-tuned features saved to: {output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
