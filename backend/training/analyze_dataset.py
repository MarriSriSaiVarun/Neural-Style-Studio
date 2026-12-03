"""
Dataset Analysis Script for WikiArt Art Style Classification
Analyzes class distribution, image sizes, and data quality
Run this BEFORE training to understand the dataset
"""

import os
import json
import csv
import logging
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ============================================================================
# CONFIG
# ============================================================================

# Resolve paths relative to script location
SCRIPT_DIR = Path(__file__).parent.parent.parent  # Go up to project root
DATASET_DIR = SCRIPT_DIR / 'dataset'
OUTPUT_DIR = SCRIPT_DIR / 'backend' / 'training' / 'analysis'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
MIN_IMAGES = 50

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_classes():
    """
    Walk dataset directory and count images per class.
    Skip classes with < MIN_IMAGES.
    """
    logger.info(f"Scanning dataset at {DATASET_DIR.absolute()}...")
    
    class_counts = {}
    
    if not DATASET_DIR.exists():
        logger.error(f"Dataset directory not found: {DATASET_DIR.absolute()}")
        return class_counts
    
    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        
        class_name = class_dir.name
        image_files = [f for f in class_dir.iterdir() 
                      if f.suffix.lower() in EXTENSIONS]
        count = len(image_files)
        
        if count >= MIN_IMAGES:
            class_counts[class_name] = count
    
    logger.info(f"Found {len(class_counts)} valid classes (>= {MIN_IMAGES} images)")
    return class_counts


def analyze_image_sizes(class_counts, max_check=200):
    """
    Sample up to max_check images and analyze dimensions.
    Returns stats: min_w, max_w, avg_w, min_h, max_h, avg_h
    """
    logger.info(f"Analyzing image sizes (sampling up to {max_check} images)...")
    
    widths = []
    heights = []
    checked = 0
    problematic = 0
    
    classes_to_check = list(class_counts.keys())
    if len(classes_to_check) > 0:
        samples_per_class = max(1, max_check // len(classes_to_check))
    else:
        return {}
    
    for class_name in classes_to_check:
        class_dir = DATASET_DIR / class_name
        image_files = list(class_dir.glob('*'))
        image_files = [f for f in image_files if f.suffix.lower() in EXTENSIONS]
        
        # Sample images from this class
        if len(image_files) > samples_per_class:
            image_files = np.random.choice(image_files, samples_per_class, replace=False)
        
        for img_path in image_files:
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
                    checked += 1
            except Exception as e:
                problematic += 1
                continue
    
    if checked == 0:
        logger.warning("No valid images found!")
        return {}
    
    stats = {
        'min_width': int(np.min(widths)),
        'max_width': int(np.max(widths)),
        'avg_width': float(np.mean(widths)),
        'min_height': int(np.min(heights)),
        'max_height': int(np.max(heights)),
        'avg_height': float(np.mean(heights)),
        'checked': checked,
        'problematic': problematic,
    }
    
    logger.info(f"Checked {checked} images | Problematic: {problematic}")
    logger.info(f"Width range: {stats['min_width']}-{stats['max_width']} (avg: {stats['avg_width']:.1f})")
    logger.info(f"Height range: {stats['min_height']}-{stats['max_height']} (avg: {stats['avg_height']:.1f})")
    
    return stats


def check_corrupted(class_counts):
    """
    Try to open every image and find corrupted files.
    Print progress every 1000 images.
    """
    logger.info("Checking for corrupted/unreadable images...")
    
    corrupted = []
    total = 0
    
    for class_name, count in class_counts.items():
        class_dir = DATASET_DIR / class_name
        image_files = [f for f in class_dir.iterdir() 
                      if f.suffix.lower() in EXTENSIONS]
        
        for img_path in image_files:
            total += 1
            if total % 1000 == 0:
                logger.info(f"  Checked {total} images...")
            
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except Exception as e:
                corrupted.append(str(img_path))
    
    logger.info(f"Total images checked: {total}")
    if corrupted:
        logger.warning(f"Found {len(corrupted)} corrupted images")
    else:
        logger.info("No corrupted images found ✓")
    
    return corrupted


def plot_class_distribution(class_counts):
    """
    Create bar chart of images per class.
    Color coding: green (>=500), yellow (200-499), red (<200)
    """
    logger.info("Creating class distribution plot...")
    
    # Sort by count descending
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    class_names = [c[0] for c in sorted_classes]
    counts = [c[1] for c in sorted_classes]
    
    # Color coding based on sample count
    colors = []
    for count in counts:
        if count >= 500:
            colors.append('#2ecc71')  # green
        elif count >= 200:
            colors.append('#f39c12')  # yellow
        else:
            colors.append('#e74c3c')  # red
    
    # Calculate statistics
    mean_count = np.mean(counts)
    max_count = np.max(counts)
    min_count = np.min(counts)
    imbalance_ratio = max_count / min_count if min_count > 0 else 0
    
    # Create plot
    fig, ax = plt.subplots(figsize=(16, 8))
    bars = ax.bar(range(len(class_names)), counts, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Add mean line
    ax.axhline(y=mean_count, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_count:.0f}')
    
    # Labels and title
    ax.set_xlabel('Art Style Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax.set_title(f'WikiArt Class Distribution (imbalance ratio: {imbalance_ratio:.1f}x)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=11)
    
    # Add counts on top of bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}',
                ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    plot_path = OUTPUT_DIR / 'class_distribution.png'
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    logger.info(f"Saved plot to {plot_path}")
    plt.close()


def generate_report(class_counts, size_stats, corrupted):
    """
    Generate formatted analysis report and save as JSON.
    """
    logger.info("Generating analysis report...")
    
    # Calculate statistics
    total_classes = len(class_counts)
    total_images = sum(class_counts.values())
    corrupted_count = len(corrupted)
    
    if total_images == 0:
        logger.error("No images found in dataset!")
        return
    
    sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    max_class = sorted_classes[0]
    min_class = sorted_classes[-1]
    mean_per_class = total_images / total_classes
    imbalance_ratio = max_class[1] / min_class[1] if min_class[1] > 0 else 0
    recommend_weighted_sampler = imbalance_ratio > 3.0
    
    # Print formatted report
    print("\n" + "="*50)
    print("DATASET ANALYSIS REPORT")
    print("="*50)
    print(f"Total classes          : {total_classes}")
    print(f"Total images           : {total_images}")
    print(f"Corrupted images       : {corrupted_count}")
    print("="*50)
    print("CLASS DISTRIBUTION")
    print("="*50)
    print(f"Most images            : {max_class[0]} ({max_class[1]} images)")
    print(f"Least images           : {min_class[0]} ({min_class[1]} images)")
    print(f"Mean per class         : {mean_per_class:.1f} images")
    print(f"Imbalance ratio (max/min) : {imbalance_ratio:.2f}x")
    print("="*50)
    print("IMAGE DIMENSIONS")
    print("="*50)
    if size_stats:
        print(f"Width range            : {size_stats['min_width']}-{size_stats['max_width']}px (avg: {size_stats['avg_width']:.0f}px)")
        print(f"Height range           : {size_stats['min_height']}-{size_stats['max_height']}px (avg: {size_stats['avg_height']:.0f}px)")
    print("="*50)
    print("RECOMMENDED SETTINGS")
    print("="*50)
    print(f"WeightedRandomSampler  : {'YES (imbalance > 3x)' if recommend_weighted_sampler else 'NO (balanced)'}")
    print(f"Min images cutoff      : {MIN_IMAGES}")
    print(f"Suggested batch size   : 32")
    print(f"Suggested image size   : 224")
    print("="*50 + "\n")
    
    # Save as JSON
    report_data = {
        'total_classes': total_classes,
        'total_images': total_images,
        'corrupted_images': corrupted_count,
        'class_distribution': dict(sorted_classes),
        'statistics': {
            'mean_per_class': mean_per_class,
            'max_images': max_class[1],
            'min_images': min_class[1],
            'imbalance_ratio': imbalance_ratio,
            'recommend_weighted_sampler': recommend_weighted_sampler,
        },
        'image_dimensions': size_stats,
        'recommended_settings': {
            'batch_size': 32,
            'image_size': 224,
            'min_images_per_class': MIN_IMAGES,
            'use_weighted_sampler': recommend_weighted_sampler,
            'train_test_split': 0.85,
        }
    }
    
    report_path = OUTPUT_DIR / 'dataset_report.json'
    with open(report_path, 'w') as f:
        json.dump(report_data, f, indent=2)
    logger.info(f"Saved report to {report_path}")
    
    return report_data


def main():
    """Main analysis pipeline"""
    logger.info("="*60)
    logger.info("ANALYZING WIKIART DATASET")
    logger.info("="*60)
    
    # Step 1: Analyze classes
    class_counts = analyze_classes()
    if not class_counts:
        logger.error("No valid classes found. Exiting.")
        return
    
    # Step 2: Check image sizes
    size_stats = analyze_image_sizes(class_counts)
    
    # Step 3: Check for corrupted files
    corrupted = check_corrupted(class_counts)
    
    # Step 4: Create visualization
    plot_class_distribution(class_counts)
    
    # Step 5: Generate report
    generate_report(class_counts, size_stats, corrupted)
    
    logger.info("="*60)
    logger.info("ANALYSIS COMPLETE ✓")
    logger.info(f"Results saved to: {OUTPUT_DIR.absolute()}")
    logger.info("="*60)


if __name__ == '__main__':
    main()
