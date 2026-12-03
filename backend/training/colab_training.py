"""
Google Colab Training Script - EfficientNetV2-S for WikiArt

INSTRUCTIONS:
1. Upload this file to Google Colab
2. Runtime > Change runtime type > Select T4 GPU
3. Mount Drive: execute cell 1
4. Set DATASET_DIR to your WikiArt dataset path
5. Set CKPT_DIR to where checkpoints will be saved
6. Run all cells sequentially

The script will:
- Download required packages
- Load WikiArt dataset from Drive
- Train EfficientNetV2-S for 60 epochs
- Save checkpoints automatically
- Auto-resume from checkpoint if it exists

After training, download the checkpoint and place locally at:
  backend/training/checkpoints/efficientnet_art.pth
"""

# ============================================================================
# SETUP CELL - Install packages
# ============================================================================

import subprocess
import sys

packages = ['torch', 'torchvision', 'Pillow', 'numpy', 'matplotlib', 'pandas', 'tqdm']
for package in packages:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package])

print("✓ All packages installed")

# ============================================================================
# CONFIG - EDIT THESE PATHS
# ============================================================================

import os
import json
from pathlib import Path

# CHANGE THESE:
DATASET_DIR = '/content/drive/MyDrive/wikiart'    # Path to WikiArt in Drive
CKPT_DIR = '/content/drive/MyDrive/NeuralStyleStudio/checkpoints'

# Auto-create checkpoint directory
os.makedirs(CKPT_DIR, exist_ok=True)

# Checkpoint paths
BEST_CKPT = os.path.join(CKPT_DIR, 'efficientnet_art.pth')
FULL_CKPT = os.path.join(CKPT_DIR, 'efficientnet_art.full.pth')
HISTORY_CSV = os.path.join(CKPT_DIR, 'training_history.csv')

# Training config
IMAGE_SIZE = 224
BATCH_SIZE = 64      # T4 has 16GB VRAM
TOTAL_EPOCHS = 60
PATIENCE = 10
PHASE2_EPOCH = 8
PHASE3_EPOCH = 20
LR_PHASE1 = 1e-3
LR_PHASE2 = 1e-4
LR_PHASE3 = 1e-5
DROPOUT = 0.4
WEIGHT_DECAY = 1e-4
TRAIN_RATIO = 0.85
MIN_IMAGES = 50

print("=" * 60)
print("CONFIGURATION")
print("=" * 60)
print(f"Dataset: {DATASET_DIR}")
print(f"Checkpoints: {CKPT_DIR}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {TOTAL_EPOCHS}")
print(f"Image size: {IMAGE_SIZE}")
print("=" * 60)

# ============================================================================
# IMPORTS
# ============================================================================

import csv
import logging
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from torchvision import models, transforms
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# DATASET CLASS
# ============================================================================

class WikiArtDataset(Dataset):
    """WikiArt dataset with stratified train/val split."""
    
    def __init__(self, root_dir, split='train', train_ratio=0.85, transform=None,
                 min_images=50, seed=42):
        self.root_dir = Path(root_dir)
        self.split = split
        self.train_ratio = train_ratio
        self.transform = transform
        self.min_images = min_images
        self.seed = seed
        
        self.samples = []
        self.classes = []
        self.class_to_idx = {}
        
        self._load_samples()
    
    def _load_samples(self):
        """Load and stratify dataset by class."""
        class_dirs = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        class_samples = defaultdict(list)
        
        for class_idx, class_dir in enumerate(class_dirs):
            self.classes.append(class_dir.name)
            self.class_to_idx[class_dir.name] = class_idx
            
            images = []
            for ext in EXTENSIONS:
                images.extend(class_dir.glob(f'*{ext}'))
                images.extend(class_dir.glob(f'*{ext.upper()}'))
            
            images = list(set(images))
            
            if len(images) < self.min_images:
                logger.warning(f"Skipping {class_dir.name}: only {len(images)} images")
                continue
            
            class_samples[class_idx] = sorted([str(p) for p in images])
        
        random.seed(self.seed)
        
        for class_idx, image_paths in class_samples.items():
            shuffled = image_paths.copy()
            random.shuffle(shuffled)
            
            split_idx = int(len(shuffled) * self.train_ratio)
            
            if self.split == 'train':
                split_samples = shuffled[:split_idx]
            else:
                split_samples = shuffled[split_idx:]
            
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
            return self.__getitem__(random.randint(0, len(self) - 1))
    
    def get_sample_weights(self, cap=8.0):
        """Compute sample weights for imbalanced dataset."""
        class_counts = Counter([label for _, label in self.samples])
        max_count = max(class_counts.values())
        
        weights = []
        for _, label in self.samples:
            w = max_count / class_counts[label]
            w = min(w, cap)
            weights.append(w)
        
        weights = np.array(weights)
        weights = weights / weights.sum()
        return torch.from_numpy(weights).double()


# ============================================================================
# MODEL CLASS
# ============================================================================

class ArtStyleClassifier(nn.Module):
    """EfficientNetV2-S with progressive unfreezing."""
    
    def __init__(self, num_classes=27, dropout=0.4):
        super().__init__()
        self.num_classes = num_classes
        
        self.backbone = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.DEFAULT
        )
        
        backbone_out_features = self.backbone.classifier[1].in_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(backbone_out_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.6),
            nn.Linear(1024, num_classes)
        )
        
        self.backbone.classifier = nn.Identity()
    
    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def set_phase(self, phase):
        """Set trainable parameters for each phase."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        if phase >= 2:
            for param in self.backbone.features[-2:].parameters():
                param.requires_grad = True
        
        if phase >= 3:
            for param in self.backbone.features[-4:].parameters():
                param.requires_grad = True
        
        for param in self.classifier.parameters():
            param.requires_grad = True
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"[Phase {phase}] Trainable: {trainable:,} / {total:,} params")


# ============================================================================
# AUGMENTATION
# ============================================================================

def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    return mixed_x, y, y[index], lam


def cutmix_data(x, y, alpha=1.0):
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
    lam = 1 - ((x2 - x1) * (y2 - y1) / (h * w))
    
    return x, y, y[index], lam


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        
        aug_choice = np.random.random()
        if aug_choice < 0.4:
            x, y_a, y_b, lam = mixup_data(x, y, alpha=0.4)
            use_mix = True
        elif aug_choice < 0.8:
            x, y_a, y_b, lam = cutmix_data(x, y, alpha=1.0)
            use_mix = True
        else:
            y_a = y
            y_b = None
            lam = 1.0
            use_mix = False
        
        optimizer.zero_grad()
        
        with torch.amp.autocast(device_type='cuda'):
            logits = model(x)
            if use_mix:
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, y_a)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            correct = (preds == y_a).sum().item()
            total_correct += correct
            total_samples += y_a.size(0)
            total_loss += loss.item() * y_a.size(0)
        
        if (batch_idx + 1) % 30 == 0:
            avg_loss = total_loss / total_samples
            acc = 100.0 * total_correct / total_samples
            logger.info(f"Epoch [{epoch}/{total_epochs}] Batch [{batch_idx + 1}/{len(train_loader)}] "
                       f"Loss: {avg_loss:.4f}, Acc: {acc:.2f}%")
    
    avg_loss = total_loss / total_samples
    avg_acc = 100.0 * total_correct / total_samples
    return avg_loss, avg_acc


@torch.no_grad()
def validate(model, val_loader, criterion, device, classes):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        correct = (preds == y)
        
        total_loss += loss.item() * y.size(0)
        total_correct += correct.sum().item()
        total_samples += y.size(0)
        
        for pred, label in zip(preds, y):
            class_total[label.item()] += 1
            if pred == label:
                class_correct[label.item()] += 1
    
    avg_loss = total_loss / total_samples
    avg_acc = 100.0 * total_correct / total_samples
    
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
# MAIN TRAINING
# ============================================================================

def main():
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    torch.backends.cudnn.benchmark = True
    
    # Load dataset
    logger.info(f"Loading dataset from {DATASET_DIR}")
    
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.4, 1.0)),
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
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    
    train_dataset = WikiArtDataset(DATASET_DIR, split='train', train_ratio=TRAIN_RATIO,
                                   transform=train_transforms, min_images=MIN_IMAGES)
    val_dataset = WikiArtDataset(DATASET_DIR, split='val', train_ratio=TRAIN_RATIO,
                                 transform=val_transforms, min_images=MIN_IMAGES)
    
    num_classes = len(train_dataset.classes)
    classes = train_dataset.classes
    logger.info(f"Classes: {num_classes}")
    
    # Data loaders
    sample_weights = train_dataset.get_sample_weights(cap=8.0)
    sampler = WeightedRandomSampler(sample_weights, len(train_dataset), replacement=True)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                             num_workers=2, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=2, pin_memory=True)
    
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Model
    model = ArtStyleClassifier(num_classes=num_classes, dropout=DROPOUT)
    model = model.to(device)
    
    # Loss
    class_counts = Counter([label for _, label in train_dataset.samples])
    class_weights = torch.zeros(num_classes, device=device)
    for idx, count in class_counts.items():
        class_weights[idx] = 1.0 / count
    class_weights = class_weights / class_weights.sum() * num_classes
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.15)
    
    # AMP
    scaler = torch.cuda.amp.GradScaler()
    
    # Resume or start fresh
    start_epoch = 1
    best_val_acc = 0.0
    patience_count = 0
    current_phase = 1
    
    if os.path.exists(FULL_CKPT):
        logger.info(f"Resuming from checkpoint...")
        ckpt = torch.load(FULL_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        start_epoch = ckpt.get('epoch', 1) + 1
        current_phase = ckpt.get('phase', 1)
        best_val_acc = ckpt.get('val_acc', 0.0)
        patience_count = ckpt.get('patience_count', 0)
        csv_mode = 'a'
    else:
        logger.info("Starting fresh training")
        model.set_phase(1)
        csv_mode = 'w'
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LR_PHASE1, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                     patience=3, min_lr=1e-7, verbose=True)
    
    # CSV
    if csv_mode == 'w':
        with open(HISTORY_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'phase', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr'])
    
    logger.info(f"Training from epoch {start_epoch} to {TOTAL_EPOCHS}")
    
    # Training loop
    for epoch in range(start_epoch, TOTAL_EPOCHS + 1):
        epoch_start = time.time()
        
        # Phase switching
        if epoch >= PHASE3_EPOCH and current_phase != 3:
            logger.info(f"★ Switching to Phase 3 (epoch {epoch})")
            current_phase = 3
            model.set_phase(3)
            optimizer = optim.AdamW(model.parameters(), lr=LR_PHASE3, weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                            patience=3, min_lr=1e-7, verbose=True)
        elif epoch >= PHASE2_EPOCH and current_phase != 2:
            logger.info(f"★ Switching to Phase 2 (epoch {epoch})")
            current_phase = 2
            model.set_phase(2)
            optimizer = optim.AdamW(model.parameters(), lr=LR_PHASE2, weight_decay=WEIGHT_DECAY)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                                            patience=3, min_lr=1e-7, verbose=True)
        
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                               device, scaler, epoch, TOTAL_EPOCHS)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, classes)
        scheduler.step(val_acc)
        
        # Log
        current_lr = optimizer.param_groups[0]['lr']
        with open(HISTORY_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, current_phase, f'{train_loss:.4f}', f'{train_acc:.2f}',
                           f'{val_loss:.4f}', f'{val_acc:.2f}', f'{current_lr:.2e}'])
        
        epoch_time = time.time() - epoch_start
        logger.info(f"Epoch {epoch:2d} | Phase {current_phase} | "
                   f"Train: {train_loss:.4f}/{train_acc:.2f}% | "
                   f"Val: {val_loss:.4f}/{val_acc:.2f}% | Time: {epoch_time:.1f}s")
        
        # Checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_count = 0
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
            torch.save(best_ckpt, BEST_CKPT)
            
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
            }
            torch.save(full_ckpt, FULL_CKPT)
        else:
            patience_count += 1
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
            }
            torch.save(full_ckpt, FULL_CKPT)
            
            if patience_count >= PATIENCE:
                logger.info(f"Early stopping: no improvement for {PATIENCE} epochs")
                break
    
    # Summary
    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")
    logger.info(f"Checkpoint: {BEST_CKPT}")
    logger.info(f"History: {HISTORY_CSV}")
    logger.info("=" * 60)
    logger.info("\nTo download checkpoint in Colab:")
    logger.info("  from google.colab import files")
    logger.info(f"  files.download('{BEST_CKPT}')")
    logger.info("\nPlace downloaded file at:")
    logger.info("  backend/training/checkpoints/efficientnet_art.pth")


# ============================================================================
# RUN
# ============================================================================

if __name__ == '__main__':
    main()
