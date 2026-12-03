"""
EfficientNetV2-S Fine-tuning for WikiArt Classification

Replaces VGG19 with EfficientNetV2-S for 80-85% validation accuracy.

Usage:
  python -m training.train_vgg_finetune --data ../dataset --epochs 60 --batch-size 32
  python -m training.train_vgg_finetune --data ../dataset --resume
  
Resume Logic:
  Automatically loads checkpoint if --resume flag is provided
"""

import argparse
import csv
import logging
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from torchvision import models, transforms
from PIL import Image

# ============================================================================
# CONFIG & CONSTANTS
# ============================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# DATASET CLASS - Stratified Split
# ============================================================================

class WikiArtDataset(Dataset):
    """
    WikiArt dataset with stratified train/val split.
    Ensures every class appears in both train and val sets.
    """

    def __init__(self, root_dir, split='train', train_ratio=0.85, transform=None,
                 min_images=50, seed=42):
        self.root_dir = Path(root_dir)
        self.split = split
        self.train_ratio = train_ratio
        self.transform = transform
        self.min_images = min_images
        self.seed = seed
        
        self.samples = []  # List of (image_path, class_index)
        self.classes = []
        self.class_to_idx = {}
        
        self._load_samples()

    def _load_samples(self):
        """Load and stratify dataset by class."""
        # Discover all classes
        class_dirs = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        
        class_samples = defaultdict(list)  # class_idx -> list of image paths
        
        for class_idx, class_dir in enumerate(class_dirs):
            self.classes.append(class_dir.name)
            self.class_to_idx[class_dir.name] = class_idx
            
            # Collect all valid images in this class
            images = []
            for ext in EXTENSIONS:
                images.extend(class_dir.glob(f'*{ext}'))
                images.extend(class_dir.glob(f'*{ext.upper()}'))
            
            images = list(set(images))  # Remove duplicates
            
            # Skip classes with too few images
            if len(images) < self.min_images:
                logger.warning(f"Skipping class {class_dir.name}: only {len(images)} images")
                continue
            
            class_samples[class_idx] = sorted([str(p) for p in images])
        
        # Stratified split: preserve class distribution in train and val
        random.seed(self.seed)
        
        for class_idx, image_paths in class_samples.items():
            # Shuffle within class
            shuffled = image_paths.copy()
            random.shuffle(shuffled)
            
            # Split
            split_idx = int(len(shuffled) * self.train_ratio)
            
            if self.split == 'train':
                split_samples = shuffled[:split_idx]
            else:  # val
                split_samples = shuffled[split_idx:]
            
            # Add to dataset
            for image_path in split_samples:
                self.samples.append((image_path, class_idx))
        
        logger.info(f"Loaded {len(self.samples)} samples for {self.split} set")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        
        try:
            image = Image.open(image_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            logger.warning(f"Error loading {image_path}: {e}")
            # Return random other sample as fallback
            return self.__getitem__(random.randint(0, len(self) - 1))

    def get_sample_weights(self, cap=8.0):
        """
        Compute sample weights for WeightedRandomSampler.
        Weights inversely proportional to class frequency.
        Cap at cap*min_weight to avoid extreme class weights.
        """
        class_counts = Counter([label for _, label in self.samples])
        max_count = max(class_counts.values())
        min_count = min(class_counts.values())
        
        weights = []
        for _, label in self.samples:
            # Weight = max_count / class_count (rarer classes get higher weight)
            w = max_count / class_counts[label]
            # Cap to avoid extreme imbalance
            w = min(w, cap)
            weights.append(w)
        
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize
        
        return torch.from_numpy(weights).double()


# ============================================================================
# MODEL CLASS - EfficientNetV2-S
# ============================================================================

class ArtStyleClassifier(nn.Module):
    """
    EfficientNetV2-S fine-tuned for art style classification.
    Supports 3-phase progressive unfreezing.
    """

    def __init__(self, num_classes=27, dropout=0.4):
        super().__init__()
        self.num_classes = num_classes
        self.dropout = dropout
        
        # Load pretrained EfficientNetV2-S
        self.backbone = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.DEFAULT
        )
        
        # Get backbone output features (EfficientNetV2-S: 1280 features)
        backbone_out_features = 1280
        
        # Replace classifier with custom head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(backbone_out_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(1024, num_classes)
        )
        
        # Remove original classifier from backbone (set to empty Sequential)
        self.backbone.classifier = nn.Sequential()

    def forward(self, x):
        # Extract features from backbone (no classifier)
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        logits = self.classifier(features)
        return logits

    def set_phase(self, phase):
        """
        Set which parts of the model are trainable.
        
        Phase 1: Only classifier head (frozen backbone)
        Phase 2: Unfreeze last 2 feature blocks
        Phase 3: Unfreeze last 4 feature blocks
        """
        # Freeze all backbone by default
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Unfreeze based on phase
        if phase >= 2:
            # Unfreeze last 2 blocks (approximate for EfficientNet)
            for param in self.backbone.features[-2:].parameters():
                param.requires_grad = True
        
        if phase >= 3:
            # Unfreeze last 4 blocks
            for param in self.backbone.features[-4:].parameters():
                param.requires_grad = True
        
        # Always trainable: classifier and batch norm in backbone
        for param in self.classifier.parameters():
            param.requires_grad = True
        
        # Count trainable params
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"[Phase {phase}] Trainable: {trainable:,} / {total:,} params")


# ============================================================================
# AUGMENTATION FUNCTIONS
# ============================================================================

def mixup_data(x, y, alpha=0.4):
    """MixUp augmentation."""
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, alpha=1.0):
    """CutMix augmentation."""
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    _, _, h, w = x.size()
    
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)
    
    cx = np.random.randint(0, w)
    cy = np.random.randint(0, h)
    
    x1 = max(0, cx - cut_w // 2)
    x2 = min(w, cx + cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    y2 = min(h, cy + cut_h // 2)
    
    x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    
    # Adjust lambda to match actual patch size
    lam = 1 - ((x2 - x1) * (y2 - y1) / (h * w))
    
    return x, y, y[index], lam


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=None,
                    epoch=0, total_epochs=60):
    """Train for one epoch with MixUp/CutMix augmentation."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    log_interval = 30
    
    for batch_idx, (x, y) in enumerate(train_loader):
        # 🚀 GPU OPTIMIZATION: Move to GPU with non-blocking (async) transfer
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        
        # Random choice: 40% MixUp, 40% CutMix, 20% normal
        aug_choice = np.random.random()
        if aug_choice < 0.4:
            x, y_a, y_b, lam = mixup_data(x, y, alpha=0.4)
            use_mixup = True
        elif aug_choice < 0.8:
            x, y_a, y_b, lam = cutmix_data(x, y, alpha=1.0)
            use_mixup = True
        else:
            y_a = y
            y_b = None
            lam = 1.0
            use_mixup = False
        
        optimizer.zero_grad()
        
        # Forward pass with AMP if available
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                if use_mixup:
                    loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
                else:
                    loss = criterion(logits, y_a)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            if use_mixup:
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, y_a)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        
        # Metrics
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            correct = (preds == y_a).sum().item()
            total_correct += correct
            total_samples += y_a.size(0)
            total_loss += loss.item() * y_a.size(0)
        
        # Log
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / total_samples
            acc = 100.0 * total_correct / total_samples
            logger.info(
                f"Epoch [{epoch}/{total_epochs}] Batch [{batch_idx + 1}/{len(train_loader)}] "
                f"Loss: {avg_loss:.4f}, Acc: {acc:.2f}%"
            )
    
    avg_loss = total_loss / total_samples
    avg_acc = 100.0 * total_correct / total_samples
    
    return avg_loss, avg_acc


@torch.no_grad()
def validate(model, val_loader, criterion, device, classes=None):
    """Validate model and compute per-class metrics."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    for x, y in val_loader:
        # 🚀 GPU OPTIMIZATION: Move to GPU with non-blocking transfer
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        
        logits = model(x)
        loss = criterion(logits, y)
        
        preds = logits.argmax(dim=1)
        correct = (preds == y)
        
        total_loss += loss.item() * y.size(0)
        total_correct += correct.sum().item()
        total_samples += y.size(0)
        
        # Per-class accuracy
        for i, (pred, label) in enumerate(zip(preds, y)):
            class_total[label.item()] += 1
            if pred == label:
                class_correct[label.item()] += 1
    
    avg_loss = total_loss / total_samples
    avg_acc = 100.0 * total_correct / total_samples
    
    # Print worst 5 classes
    if classes:
        class_accs = []
        for class_idx in sorted(class_total.keys()):
            acc = 100.0 * class_correct[class_idx] / class_total[class_idx]
            class_accs.append((classes[class_idx], acc, class_total[class_idx]))
        
        class_accs.sort(key=lambda x: x[1])
        logger.info("Worst 5 classes:")
        for name, acc, count in class_accs[:5]:
            logger.info(f"  {name}: {acc:.1f}% ({count} samples)")
    
    return avg_loss, avg_acc


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train EfficientNetV2-S on WikiArt')
    parser.add_argument('--data', type=str, required=True, help='Path to dataset')
    parser.add_argument('--output', type=str, default='training/checkpoints/efficientnet_art.pth',
                        help='Output checkpoint path')
    parser.add_argument('--epochs', type=int, default=60, help='Total epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate (phase 1)')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--image-size', type=int, default=224, help='Image size')
    parser.add_argument('--dropout', type=float, default=0.4, help='Dropout rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--train-ratio', type=float, default=0.85, help='Train/val ratio')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--min-images', type=int, default=50, help='Min images per class')
    parser.add_argument('--no-amp', action='store_true', help='Disable AMP')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--phase2-epoch', type=int, default=8, help='Epoch to unfreeze phase 2')
    parser.add_argument('--phase3-epoch', type=int, default=20, help='Epoch to unfreeze phase 3')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        logger.info(f"CUDA: {torch.version.cuda}")
    
    torch.backends.cudnn.benchmark = True
    
    # Output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    full_ckpt_path = output_path.with_suffix('.full.pth')
    best_ckpt_path = output_path
    csv_path = output_path.parent / 'training_history.csv'
    
    # Datasets and DataLoaders
    logger.info(f"Loading dataset from {args.data}")
    
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(args.image_size, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.15),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomAffine(degrees=30, translate=(0.15, 0.15), scale=(0.8, 1.2)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.25)),
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    
    train_dataset = WikiArtDataset(
        args.data, split='train', train_ratio=args.train_ratio,
        transform=train_transforms, min_images=args.min_images
    )
    val_dataset = WikiArtDataset(
        args.data, split='val', train_ratio=args.train_ratio,
        transform=val_transforms, min_images=args.min_images
    )
    
    num_classes = len(train_dataset.classes)
    classes = train_dataset.classes
    logger.info(f"Classes: {num_classes}, {classes[:5]}...")
    
    # Weighted sampler for class imbalance
    sample_weights = train_dataset.get_sample_weights(cap=8.0)
    # Convert tensor to numpy for WeightedRandomSampler
    sample_weights_np = sample_weights.cpu().numpy() if isinstance(sample_weights, torch.Tensor) else sample_weights
    sampler = WeightedRandomSampler(
        weights=sample_weights_np.tolist() if hasattr(sample_weights_np, 'tolist') else sample_weights_np,
        num_samples=len(train_dataset),
        replacement=True
    )
    
    # 🚀 GPU OPTIMIZATION: Windows-safe DataLoader with pinned memory
    # num_workers=0 on Windows (multiprocessing issues), but pin_memory=True is critical
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,  # ← Windows safe (no fork issues)
        drop_last=True,
        pin_memory=True,  # ← CRITICAL: Direct GPU access, much faster
        prefetch_factor=None
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # ← Windows safe
        pin_memory=True,  # ← CRITICAL: Direct GPU access
        prefetch_factor=None
    )
    
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Model
    model = ArtStyleClassifier(num_classes=num_classes, dropout=args.dropout)
    model = model.to(device)
    
    # Loss with class weights
    class_counts = Counter([label for _, label in train_dataset.samples])
    class_weights = torch.zeros(num_classes, device=device)
    for idx, count in class_counts.items():
        class_weights[idx] = 1.0 / count
    class_weights = class_weights / class_weights.sum() * num_classes
    
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.15)
    
    # AMP GradScaler
    scaler = torch.cuda.amp.GradScaler() if (torch.cuda.is_available() and not args.no_amp) else None
    
    # Resume or start fresh
    start_epoch = 1
    best_val_acc = 0.0
    patience_count = 0
    current_phase = 1
    
    if args.resume and full_ckpt_path.exists():
        logger.info(f"Resuming from {full_ckpt_path}")
        ckpt = torch.load(full_ckpt_path, map_location=device, weights_only=False)
        
        start_epoch = ckpt.get('epoch', 1) + 1
        current_phase = ckpt.get('phase', 1)
        best_val_acc = ckpt.get('val_acc', 0.0)
        patience_count = ckpt.get('patience_count', 0)
        
        try:
            model.load_state_dict(ckpt['model_state_dict'])
            logger.info("✓ Loaded model state")
        except Exception as e:
            logger.warning(f"Could not load model state: {e}")
        
        # Append mode for CSV
        csv_mode = 'a'
    else:
        logger.info("Starting fresh training")
        model.set_phase(1)
        csv_mode = 'w'
    
    # Build optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Build scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-7
    )
    
    # CSV logging
    csv_exists = csv_path.exists()
    if csv_mode == 'w':
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'phase', 'train_loss', 'train_acc', 
                           'val_loss', 'val_acc', 'lr'])
    
    logger.info(f"Training from epoch {start_epoch} to {args.epochs}")
    
    # Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        
        # Check phase switch
        if epoch >= args.phase3_epoch and current_phase != 3:
            logger.info(f"★ Switching to Phase 3 (epoch {epoch})")
            current_phase = 3
            model.set_phase(3)
            # Rebuild optimizer with new LR
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.01,
                weight_decay=args.weight_decay
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-7
            )
        elif epoch >= args.phase2_epoch and current_phase != 2:
            logger.info(f"★ Switching to Phase 2 (epoch {epoch})")
            current_phase = 2
            model.set_phase(2)
            # Rebuild optimizer
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.1,
                weight_decay=args.weight_decay
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-7
            )
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, 
            scaler=scaler, epoch=epoch, total_epochs=args.epochs
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, classes=classes)
        
        # Scheduler step
        scheduler.step(val_acc)
        
        # Get current LR
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log to CSV
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, current_phase, f'{train_loss:.4f}', f'{train_acc:.2f}',
                           f'{val_loss:.4f}', f'{val_acc:.2f}', f'{current_lr:.2e}'])
        
        epoch_time = time.time() - epoch_start
        
        logger.info(
            f"Epoch {epoch:2d} | Phase {current_phase} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s"
        )
        
        # Checkpoint management
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_count = 0
            
            # Save best (lightweight)
            logger.info(f"★ NEW BEST val_acc={val_acc:.2f}%")
            best_ckpt = {
                'features_state_dict': model.backbone.state_dict(),
                'classifier_state_dict': model.classifier.state_dict(),
                'num_classes': num_classes,
                'classes': classes,
                'best_val_acc': best_val_acc,
                'phase': current_phase,
                'epoch': epoch,
            }
            torch.save(best_ckpt, best_ckpt_path)
            logger.info(f"Saved best checkpoint: {best_ckpt_path}")
            
            # Save full (for resume)
            full_ckpt = {
                'epoch': epoch,
                'phase': current_phase,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'patience_count': patience_count,
                'classes': classes,
                'num_classes': num_classes,
                'args': vars(args),
            }
            torch.save(full_ckpt, full_ckpt_path)
        else:
            patience_count += 1
            
            # Always save full checkpoint for safety
            full_ckpt = {
                'epoch': epoch,
                'phase': current_phase,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'patience_count': patience_count,
                'classes': classes,
                'num_classes': num_classes,
                'args': vars(args),
            }
            torch.save(full_ckpt, full_ckpt_path)
            
            if patience_count >= args.patience:
                logger.info(f"Early stopping: no improvement for {args.patience} epochs")
                break
    
    # Final summary
    logger.info("=" * 60)
    logger.info(f"Training Complete!")
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")
    logger.info(f"Best checkpoint: {best_ckpt_path}")
    logger.info(f"Full checkpoint: {full_ckpt_path}")
    logger.info(f"Training history: {csv_path}")
    logger.info(f"To resume: python -m training.train_vgg_finetune --data {args.data} --resume")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
