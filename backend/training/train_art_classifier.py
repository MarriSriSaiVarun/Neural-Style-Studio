"""
EfficientNet-B3 Art Style Classifier — 3-Phase Progressive Unfreezing.

Phase 1: Freeze backbone, train classifier head only       (fast pattern learning)
Phase 2: Unfreeze top 2 blocks + head                      (adapt high-level features)
Phase 3: Unfreeze all, discriminative LR per layer group   (fine-tune without forgetting)

Dataset: WikiArt images capped to N per class, stratified train/val/test split.

Usage (from backend/):
    python -m training.train_art_classifier --data ..\\dataset
"""

import argparse
import csv
import json
import logging
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models
from PIL import Image

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Logging
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("art_train")

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Dataset — Balanced, Stratified, Clean
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class BalancedArtDataset(Dataset):
    """Loads images for ONE split (train/val/test) with exact per-class balance."""

    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __init__(self, samples: list, classes: list, image_size: int, augment: bool):
        """
        Args:
            samples: list of (path_str, label_int)
            classes: ordered list of class names
            image_size: resize target
            augment: if True, apply training augmentations
        """
        self.samples = samples
        self.classes = classes
        self.num_classes = len(classes)

        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                transforms.RandomRotation(15),
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(image_size + 32),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img), label
        except Exception:
            return self.__getitem__(random.randint(0, len(self) - 1))


def build_balanced_splits(
    data_root: str,
    cap_per_class: int = 500,
    min_per_class: int = 400,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    """
    Build perfectly balanced train/val/test splits.

    Returns:
        classes: sorted list of class names
        train_samples, val_samples, test_samples: lists of (path_str, label_int)
    """
    root = Path(data_root)
    rng = random.Random(seed)

    # Discover classes
    raw: dict[str, list[str]] = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        imgs = [str(f) for f in d.iterdir() if f.is_file() and f.suffix.lower() in EXTS]
        if len(imgs) >= min_per_class:
            raw[d.name] = imgs
        else:
            log.warning(f"  SKIP '{d.name}' — {len(imgs)} images (need ≥{min_per_class})")

    classes = sorted(raw.keys())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_samples, val_samples, test_samples = [], [], []

    for cls_name in classes:
        imgs = raw[cls_name]
        rng.shuffle(imgs)
        imgs = imgs[:cap_per_class]  # cap per class

        n = len(imgs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        # rest goes to test

        label = class_to_idx[cls_name]
        train_samples.extend([(p, label) for p in imgs[:n_train]])
        val_samples.extend([(p, label) for p in imgs[n_train:n_train + n_val]])
        test_samples.extend([(p, label) for p in imgs[n_train + n_val:]])

    # Final shuffle within splits
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)

    return classes, train_samples, val_samples, test_samples


def print_split_report(classes, train, val, test):
    log.info("=" * 70)
    log.info("DATASET REPORT — BALANCED SPLITS")
    log.info("=" * 70)
    log.info(f"  Classes: {len(classes)}")
    log.info(f"  Train  : {len(train)}")
    log.info(f"  Val    : {len(val)}")
    log.info(f"  Test   : {len(test)}")
    log.info(f"  Total  : {len(train) + len(val) + len(test)}")

    tr_c = Counter(l for _, l in train)
    va_c = Counter(l for _, l in val)
    te_c = Counter(l for _, l in test)

    log.info("")
    log.info(f"  {'Class':35s}  Train  Val  Test")
    log.info(f"  {'─' * 35}  ─────  ───  ────")
    for i, c in enumerate(classes):
        log.info(f"  {c:35s}  {tr_c.get(i,0):5d}  {va_c.get(i,0):3d}  {te_c.get(i,0):4d}")

    # Verify balance
    tr_vals = list(tr_c.values())
    ratio = max(tr_vals) / max(min(tr_vals), 1)
    log.info(f"\n  Train imbalance ratio: {ratio:.2f}x (should be ~1.0)")
    log.info("=" * 70)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Model — EfficientNet-B3 with Art Classification Head
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ArtStyleClassifier(nn.Module):
    """EfficientNet-B3 backbone + art classification head."""

    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)

        # Backbone = features (the conv stack)
        self.features = backbone.features

        # Pool
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classification head
        in_features = backbone.classifier[1].in_features  # 1536 for B3
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes),
        )

        # Init head weights
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                nn.init.zeros_(m.bias)

        # Freeze everything initially (Phase 1 state)
        self.freeze_all()

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    # ── Freeze / Unfreeze helpers ──

    def freeze_all(self):
        """Phase 1: freeze entire backbone."""
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_top_blocks(self, n_blocks: int = 2):
        """Phase 2: unfreeze the last n blocks of the backbone."""
        total_blocks = len(self.features)
        for i, block in enumerate(self.features):
            if i >= total_blocks - n_blocks:
                for p in block.parameters():
                    p.requires_grad = True

    def unfreeze_all(self):
        """Phase 3: unfreeze everything."""
        for p in self.features.parameters():
            p.requires_grad = True

    def get_layer_groups(self):
        """
        Return param groups for discriminative LR in Phase 3.
        [early_layers, mid_layers, top_layers, classifier]
        """
        n = len(self.features)
        # Split backbone into 3 groups: early (0..n//3), mid (n//3..2n//3), top (2n//3..n)
        cut1 = n // 3
        cut2 = 2 * n // 3

        early = []
        for block in self.features[:cut1]:
            early.extend(block.parameters())

        mid = []
        for block in self.features[cut1:cut2]:
            mid.extend(block.parameters())

        top = []
        for block in self.features[cut2:]:
            top.extend(block.parameters())

        head = list(self.classifier.parameters())

        return early, mid, top, head

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Training Engine
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, scaler=None, mixup_alpha=0.0):
    model.train()
    total_loss = correct = total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # MixUp
        if mixup_alpha > 0:
            lam = random.betavariate(mixup_alpha, mixup_alpha)
            lam = max(lam, 1 - lam)
            idx = torch.randperm(images.size(0), device=device)
            images = lam * images + (1 - lam) * images[idx]
            labels_a, labels_b = labels, labels[idx]
        else:
            lam = 1.0
            labels_a = labels_b = labels

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                out = model(images)
                loss = lam * criterion(out, labels_a) + (1 - lam) * criterion(out, labels_b)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images)
            loss = lam * criterion(out, labels_a) + (1 - lam) * criterion(out, labels_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        scheduler.step()

        total_loss += loss.item() * images.size(0)
        _, preds = out.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()  # eval against original labels

        if (batch_idx + 1) % 20 == 0:
            lr_now = optimizer.param_groups[-1]["lr"]
            total_samples = len(loader.dataset)
            total_batches = len(loader)
            log.info(
                f"  [Ep {epoch}] {batch_idx+1}/{total_batches} | {total}/{total_samples}  "
                f"Loss={loss.item():.4f}  Acc={100.*correct/total:.1f}%  LR={lr_now:.2e}"
            )

    return total_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes, class_names=None):
    model.eval()
    total_loss = correct = total = 0
    per_class_correct = [0] * num_classes
    per_class_total = [0] * num_classes

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        loss = criterion(out, labels)

        total_loss += loss.item() * images.size(0)
        _, preds = out.max(1)
        total += labels.size(0)
        correct += preds.eq(labels).sum().item()

        for p, l in zip(preds, labels):
            per_class_total[l.item()] += 1
            if p.item() == l.item():
                per_class_correct[l.item()] += 1

    avg_loss = total_loss / max(total, 1)
    avg_acc = 100. * correct / max(total, 1)

    # Per-class accuracy
    per_class_acc = {}
    names = class_names or [str(i) for i in range(num_classes)]
    for i in range(num_classes):
        if per_class_total[i] > 0:
            per_class_acc[names[i]] = 100. * per_class_correct[i] / per_class_total[i]
        else:
            per_class_acc[names[i]] = 0.0

    return avg_loss, avg_acc, per_class_acc


def print_per_class_accuracy(per_class_acc, phase_name):
    log.info(f"\n  Per-class accuracy ({phase_name}):")
    for name, acc in sorted(per_class_acc.items()):
        bar = "█" * int(acc / 5)
        log.info(f"    {name:35s}: {acc:5.1f}%  {bar}")
    avg = sum(per_class_acc.values()) / len(per_class_acc)
    log.info(f"    {'MEAN':35s}: {avg:5.1f}%")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Phase Runner
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_phase(
    phase_num, phase_name,
    model, train_loader, val_loader,
    optimizer, scheduler, criterion, scaler,
    device, num_epochs, epoch_offset,
    num_classes, class_names,
    best_val_acc, output_path,
    history_rows, mixup_alpha=0.0,
):
    """Run one training phase. Returns updated best_val_acc and full epoch_offset."""

    log.info(f"\n{'='*70}")
    log.info(f"PHASE {phase_num}: {phase_name}")
    total, trainable = model.count_params()
    log.info(f"  Trainable: {trainable:,} / {total:,}")
    log.info(f"  Epochs: {epoch_offset+1} → {epoch_offset+num_epochs}")
    log.info(f"  MixUp alpha: {mixup_alpha}")
    log.info(f"{'='*70}\n")

    patience = 5
    patience_counter = 0

    for ep in range(1, num_epochs + 1):
        global_ep = epoch_offset + ep
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, global_ep, scaler, mixup_alpha,
        )
        val_loss, val_acc, per_class = evaluate(
            model, val_loader, criterion, device, num_classes, class_names,
        )

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[-1]["lr"]

        tag = ""
        if val_acc > best_val_acc:
            tag = "  ★ BEST"
            best_val_acc = val_acc
            patience_counter = 0

            # Save best model
            torch.save({
                "phase": phase_num,
                "epoch": global_ep,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_acc": best_val_acc,
                "classes": class_names,
                "num_classes": num_classes,
            }, str(output_path))

            # Also save features-only for the style transfer pipeline
            feat_path = output_path.with_name("art_features.pth")
            torch.save({
                "features_state_dict": model.features.state_dict(),
                "classes": class_names,
                "num_classes": num_classes,
                "best_val_acc": best_val_acc,
            }, str(feat_path))

            log.info(f"  → Saved best model: val_acc={best_val_acc:.2f}%")
        else:
            patience_counter += 1

        log.info(
            f"Epoch {global_ep:2d} ({elapsed:.0f}s)  "
            f"Train: {train_loss:.4f} / {train_acc:.1f}%  |  "
            f"Val: {val_loss:.4f} / {val_acc:.1f}%  |  "
            f"LR: {lr_now:.2e}{tag}"
        )

        history_rows.append({
            "phase": phase_num, "epoch": global_ep,
            "train_loss": f"{train_loss:.6f}", "train_acc": f"{train_acc:.2f}",
            "val_loss": f"{val_loss:.6f}", "val_acc": f"{val_acc:.2f}",
            "lr": f"{lr_now:.8f}",
        })

        # Early stop within phase
        if patience_counter >= patience:
            log.info(f"  Early stop in Phase {phase_num} (no improvement for {patience} epochs)")
            break

    # Print per-class at end of phase
    _, _, per_class = evaluate(model, val_loader, criterion, device, num_classes, class_names)
    print_per_class_accuracy(per_class, f"Phase {phase_num} End")

    return best_val_acc, epoch_offset + num_epochs


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B3 on WikiArt (3-phase)")
    parser.add_argument("--data",            type=str, required=True)
    parser.add_argument("--output",          type=str, default="training/checkpoints/efficientnet_art.pth")
    parser.add_argument("--cap-per-class",   type=int, default=500)
    parser.add_argument("--min-per-class",   type=int, default=400)
    parser.add_argument("--epochs-phase1",   type=int, default=5,  help="Epochs for Phase 1 (head only)")
    parser.add_argument("--epochs-phase2",   type=int, default=5,  help="Epochs for Phase 2 (top blocks)")
    parser.add_argument("--epochs-phase3",   type=int, default=5,  help="Epochs for Phase 3 (full, disc. LR)")
    parser.add_argument("--batch-size",      type=int, default=32)
    parser.add_argument("--image-size",      type=int, default=224)
    parser.add_argument("--dropout",         type=float, default=0.4)
    parser.add_argument("--num-workers",     type=int, default=4, help="Parallel workers for data loading (0=no parallel)")
    args = parser.parse_args()

    # ── Device ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")
    if device.type == "cuda":
        log.info(f"  GPU  : {torch.cuda.get_device_name(0)}")
        log.info(f"  CUDA : {torch.version.cuda}")
        torch.backends.cudnn.benchmark = True
    else:
        log.warning("No GPU — training on CPU. Very slow!")

    # ── Dataset ──
    log.info(f"\nLoading dataset: {args.data}")
    classes, train_s, val_s, test_s = build_balanced_splits(
        args.data, cap_per_class=args.cap_per_class,
        min_per_class=args.min_per_class,
    )
    print_split_report(classes, train_s, val_s, test_s)

    num_classes = len(classes)

    train_ds = BalancedArtDataset(train_s, classes, args.image_size, augment=True)
    val_ds   = BalancedArtDataset(val_s,   classes, args.image_size, augment=False)
    test_ds  = BalancedArtDataset(test_s,  classes, args.image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type=="cuda"), drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=(device.type=="cuda"))
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=(device.type=="cuda"))

    # ── Data Loading Optimization ──
    log.info(f"\n⚡ DATA LOADING OPTIMIZATION")
    log.info(f"  Workers      : {args.num_workers} (parallel CPU threads)")
    log.info(f"  Pin Memory   : {device.type=='cuda'} (faster GPU transfer)")
    log.info(f"  Batch Size   : {args.batch_size}")

    # ── Model ──
    log.info(f"\nBuilding EfficientNet-B3 classifier ({num_classes} classes)...")
    model = ArtStyleClassifier(num_classes=num_classes, dropout=args.dropout).to(device)

    total, trainable = model.count_params()
    log.info(f"  Total params    : {total:,}")
    log.info(f"  Trainable (P1)  : {trainable:,}")

    # ── Loss ──
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── AMP ──
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    log.info(f"  AMP: {'ON' if use_amp else 'OFF'}")

    # ── Output ──
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = output_path.parent / "training_history.csv"
    history_rows = []

    best_val_acc = 0.0

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # PHASE 1 — Classifier head only (backbone frozen)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model.freeze_all()

    head_params = list(model.classifier.parameters())
    optimizer1 = optim.AdamW(head_params, lr=3e-3, weight_decay=1e-4)
    steps1 = args.epochs_phase1 * len(train_loader)
    scheduler1 = optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=3e-3, total_steps=steps1)

    best_val_acc, offset = run_phase(
        1, "HEAD ONLY (backbone frozen ❄️)",
        model, train_loader, val_loader,
        optimizer1, scheduler1, criterion, scaler,
        device, args.epochs_phase1, 0,
        num_classes, classes, best_val_acc, output_path,
        history_rows, mixup_alpha=0.0,
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # PHASE 2 — Unfreeze top 2 backbone blocks + head
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model.unfreeze_top_blocks(2)

    trainable_p2 = [p for p in model.parameters() if p.requires_grad]
    optimizer2 = optim.AdamW(trainable_p2, lr=3e-4, weight_decay=1e-4)
    steps2 = args.epochs_phase2 * len(train_loader)
    scheduler2 = optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=3e-4, total_steps=steps2)

    best_val_acc, offset = run_phase(
        2, "TOP 2 BLOCKS + HEAD (progressive unfreeze 🔥)",
        model, train_loader, val_loader,
        optimizer2, scheduler2, criterion, scaler,
        device, args.epochs_phase2, offset,
        num_classes, classes, best_val_acc, output_path,
        history_rows, mixup_alpha=0.2,
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # PHASE 3 — Full unfreeze with discriminative LR
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model.unfreeze_all()

    early, mid, top, head = model.get_layer_groups()
    param_groups = [
        {"params": early, "lr": 1e-5},
        {"params": mid,   "lr": 5e-5},
        {"params": top,   "lr": 1e-4},
        {"params": head,  "lr": 1e-4},
    ]
    optimizer3 = optim.AdamW(param_groups, weight_decay=1e-4)
    steps3 = args.epochs_phase3 * len(train_loader)
    # OneCycleLR uses the max_lr from each param group
    scheduler3 = optim.lr_scheduler.OneCycleLR(
        optimizer3,
        max_lr=[1e-5, 5e-5, 1e-4, 1e-4],
        total_steps=steps3,
    )

    # Lower label smoothing in Phase 3
    criterion3 = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc, offset = run_phase(
        3, "FULL NETWORK — DISCRIMINATIVE LR 🔥🔥",
        model, train_loader, val_loader,
        optimizer3, scheduler3, criterion3, scaler,
        device, args.epochs_phase3, offset,
        num_classes, classes, best_val_acc, output_path,
        history_rows, mixup_alpha=0.2,
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TEST SET — Final evaluation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    log.info(f"\n{'='*70}")
    log.info("FINAL TEST SET EVALUATION")
    log.info(f"{'='*70}")

    # Load best checkpoint
    ckpt = torch.load(str(output_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_acc, test_per_class = evaluate(
        model, test_loader, criterion, device, num_classes, classes,
    )
    log.info(f"  Test Loss    : {test_loss:.4f}")
    log.info(f"  Test Accuracy: {test_acc:.2f}%")
    print_per_class_accuracy(test_per_class, "TEST SET (held-out)")

    # ── Save history CSV ──
    with open(history_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["phase", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        writer.writeheader()
        writer.writerows(history_rows)

    # ── Save test results ──
    results_path = output_path.parent / "test_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "test_acc": test_acc,
            "test_loss": test_loss,
            "best_val_acc": best_val_acc,
            "per_class_accuracy": test_per_class,
            "classes": classes,
            "num_classes": num_classes,
        }, f, indent=2)

    # ── Final summary ──
    log.info(f"\n{'='*70}")
    log.info("TRAINING COMPLETE")
    log.info(f"  Best Val Acc  : {best_val_acc:.2f}%")
    log.info(f"  Test Acc      : {test_acc:.2f}%")
    log.info(f"  Best model    : {output_path}")
    log.info(f"  History CSV   : {history_path}")
    log.info(f"  Test results  : {results_path}")
    log.info(f"{'='*70}")


if __name__ == "__main__":
    main()
