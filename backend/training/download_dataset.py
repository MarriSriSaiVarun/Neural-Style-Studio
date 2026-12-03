"""
Download and prepare datasets for training.

Datasets:
  1. WikiArt — art images categorized by style (for VGG fine-tuning + AdaIN style images)
  2. COCO 2017 val — natural images (for AdaIN content images)

Usage:
  python -m training.download_dataset --dataset wikiart --output training/data
  python -m training.download_dataset --dataset coco --output training/data
  python -m training.download_dataset --dataset all --output training/data
"""

import os
import io
import zipfile
import tarfile
import argparse
import logging
import shutil
from pathlib import Path
from urllib.request import urlretrieve
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# WikiArt style categories that map to our preset styles
WIKIART_STYLES = {
    "Impressionism": "impressionism",
    "Post_Impressionism": "post_impressionism",
    "Cubism": "cubism",
    "Expressionism": "expressionism",
    "Abstract_Expressionism": "abstract",
    "Renaissance": "renaissance",
    "Pop_Art": "pop_art",
    "Ukiyo_e": "ukiyo_e",
    "Art_Nouveau": "art_nouveau",
    "Baroque": "baroque",
}

# COCO 2017 validation set URL (5000 images, ~1GB)
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"

# WikiArt can be downloaded from various mirrors. We'll use a subset approach.
# Since WikiArt full dataset requires specific access, we provide a script
# that works with a local directory or downloads from available sources.


def download_file(url, dest_path, desc="", max_retries=5):
    """Download a file with progress reporting and retry logic."""
    import time as _time
    from urllib.error import URLError

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists():
        logger.info(f"Already exists: {dest_path}")
        return dest_path

    partial_path = Path(str(dest_path) + ".partial")

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Downloading {desc or url} (attempt {attempt}/{max_retries})...")

            def progress_hook(count, block_size, total_size):
                if total_size > 0 and count % 200 == 0:
                    pct = count * block_size * 100 // total_size
                    mb = count * block_size / (1024 * 1024)
                    total_mb = total_size / (1024 * 1024)
                    print(f"\r  {pct}% ({mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)

            urlretrieve(url, str(partial_path), reporthook=progress_hook)
            print()

            # Rename partial to final
            partial_path.rename(dest_path)
            logger.info(f"Saved to {dest_path}")
            return dest_path

        except (ConnectionError, URLError, OSError, IOError) as e:
            print()
            logger.warning(f"Download failed (attempt {attempt}): {e}")
            partial_path.unlink(missing_ok=True)
            if attempt < max_retries:
                wait = min(30, 5 * attempt)
                logger.info(f"Retrying in {wait}s...")
                _time.sleep(wait)
            else:
                raise RuntimeError(f"Failed to download after {max_retries} attempts: {url}") from e


def download_coco_val(output_dir):
    """Download COCO 2017 validation images."""
    output_dir = Path(output_dir)
    coco_dir = output_dir / "coco_val2017"

    if coco_dir.exists() and len(list(coco_dir.glob("*.jpg"))) > 100:
        logger.info(f"COCO val2017 already exists at {coco_dir} ({len(list(coco_dir.glob('*.jpg')))} images)")
        return coco_dir

    zip_path = output_dir / "val2017.zip"
    download_file(COCO_VAL_URL, zip_path, "COCO 2017 validation set")

    logger.info("Extracting COCO val2017...")
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(output_dir))

    # Rename extracted folder
    extracted = output_dir / "val2017"
    if extracted.exists() and not coco_dir.exists():
        extracted.rename(coco_dir)

    # Clean up zip
    zip_path.unlink(missing_ok=True)
    count = len(list(coco_dir.glob("*.jpg")))
    logger.info(f"COCO val2017 ready: {count} images in {coco_dir}")
    return coco_dir


def prepare_wikiart_from_local(source_dir, output_dir):
    """
    Organize WikiArt images from a local directory into style categories.

    Expected source structure (flexible):
      source_dir/
        Impressionism/
          image1.jpg
          ...
        Cubism/
          ...

    Or flat with style in filename:
      source_dir/
        impressionism_image1.jpg
        cubism_image2.jpg
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir) / "wikiart"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source_dir.exists():
        logger.error(f"Source directory not found: {source_dir}")
        return None

    total = 0
    # Check for subdirectory structure
    for subdir in source_dir.iterdir():
        if subdir.is_dir():
            style_name = subdir.name.lower().replace(" ", "_")
            dest = output_dir / style_name
            dest.mkdir(parents=True, exist_ok=True)

            images = list(subdir.glob("*.jpg")) + list(subdir.glob("*.png")) + list(subdir.glob("*.jpeg"))
            for img in images:
                shutil.copy2(str(img), str(dest / img.name))
                total += 1

    if total == 0:
        # Try flat structure
        images = list(source_dir.glob("*.jpg")) + list(source_dir.glob("*.png"))
        for img in images:
            shutil.copy2(str(img), str(output_dir / img.name))
            total += 1

    logger.info(f"WikiArt prepared: {total} images in {output_dir}")
    return output_dir


def create_wikiart_from_presets(preset_dir, output_dir, augment_count=50):
    """
    Create a minimal WikiArt-like dataset from the existing preset style images.
    Applies random augmentations to create more training samples.
    This is a fallback when the full WikiArt dataset is not available.
    """
    from PIL import Image
    from torchvision import transforms

    preset_dir = Path(preset_dir)
    output_dir = Path(output_dir) / "wikiart"
    output_dir.mkdir(parents=True, exist_ok=True)

    augment = transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.05),
        transforms.RandomRotation(15),
    ])

    total = 0
    for img_path in sorted(preset_dir.glob("*.jpg")):
        style_name = img_path.stem
        style_dir = output_dir / style_name
        style_dir.mkdir(parents=True, exist_ok=True)

        img = Image.open(str(img_path)).convert("RGB")
        # Save original
        img.save(str(style_dir / f"{style_name}_original.jpg"), quality=95)
        total += 1

        # Generate augmented versions
        for i in range(augment_count):
            aug_img = augment(img)
            aug_img.save(str(style_dir / f"{style_name}_aug_{i:03d}.jpg"), quality=90)
            total += 1

    logger.info(f"Created augmented WikiArt dataset: {total} images from {len(list(preset_dir.glob('*.jpg')))} presets")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Download training datasets")
    parser.add_argument("--dataset", choices=["wikiart", "coco", "all", "presets"], default="all",
                        help="Which dataset to download")
    parser.add_argument("--output", type=str, default="training/data",
                        help="Output directory for datasets")
    parser.add_argument("--wikiart-source", type=str, default=None,
                        help="Path to local WikiArt directory (if you have it downloaded)")
    parser.add_argument("--augment-count", type=int, default=50,
                        help="Number of augmented images per preset style (for --dataset presets)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("coco", "all"):
        logger.info("=" * 60)
        logger.info("Downloading COCO 2017 validation set...")
        logger.info("=" * 60)
        download_coco_val(output_dir)

    if args.dataset in ("wikiart", "all"):
        logger.info("=" * 60)
        logger.info("Preparing WikiArt dataset...")
        logger.info("=" * 60)
        if args.wikiart_source:
            prepare_wikiart_from_local(args.wikiart_source, output_dir)
        else:
            logger.info(
                "No WikiArt source provided. Using preset augmentation as fallback.\n"
                "For best results, download WikiArt manually and provide --wikiart-source path.\n"
                "WikiArt dataset: https://www.kaggle.com/datasets/ipythonx/wikiart-gangogh-creating-art-gan\n"
                "Falling back to augmenting preset style images..."
            )
            preset_dir = Path(__file__).parent.parent / "styles" / "presets"
            create_wikiart_from_presets(preset_dir, output_dir, args.augment_count)

    if args.dataset == "presets":
        logger.info("=" * 60)
        logger.info("Creating augmented dataset from preset styles...")
        logger.info("=" * 60)
        preset_dir = Path(__file__).parent.parent / "styles" / "presets"
        create_wikiart_from_presets(preset_dir, output_dir, args.augment_count)

    logger.info("=" * 60)
    logger.info("Dataset preparation complete!")
    logger.info(f"Data directory: {output_dir.resolve()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
