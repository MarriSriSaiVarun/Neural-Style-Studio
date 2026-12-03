import os
from pathlib import Path


class Config:
    BASE_DIR = Path(__file__).parent
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    CONTENT_UPLOAD_DIR = UPLOAD_FOLDER / "content"
    STYLE_UPLOAD_DIR = UPLOAD_FOLDER / "custom_styles"
    OUTPUT_DIR = BASE_DIR / "outputs"
    PRESET_DIR = BASE_DIR / "styles" / "presets"
    PRESET_MANIFEST = PRESET_DIR / "manifest.json"

    MAX_IMAGE_SIZE = 1024
    DEFAULT_IMAGE_SIZE = 256
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    MAX_UPLOAD_SIZE_MB = 20

    DEFAULT_NUM_ITERATIONS = 150
    MAX_NUM_ITERATIONS = 1000
    DEFAULT_STYLE_WEIGHT = 1e6
    DEFAULT_CONTENT_WEIGHT = 1.0
    DEFAULT_TV_WEIGHT = 1e-3

    CONTENT_LAYERS = ["conv4_2"]
    STYLE_LAYERS = ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]
    STYLE_LAYER_WEIGHTS = {
        "conv1_1": 1.0,
        "conv2_1": 0.8,
        "conv3_1": 0.6,
        "conv4_1": 0.4,
        "conv5_1": 0.2,
    }

    # Trained model paths
    CHECKPOINT_DIR = BASE_DIR / "training" / "checkpoints"
    ADAIN_MODEL_PATH = CHECKPOINT_DIR / "adain_decoder.pth"
    FINETUNED_VGG_PATH = CHECKPOINT_DIR / "vgg19_art_finetuned.pth"
    
    # EfficientNet-B3 art style classifier (24 art styles)
    # Trained: April 2026 | Best Val Acc: 60.1% | Phase 3, Epoch 34
    EFFICIENTNET_ART_CLASSIFIER_PATH = CHECKPOINT_DIR / "efficientnet_art.pth"
    EFFICIENTNET_NUM_CLASSES = 24

    # Default method: "gatys" (optimization) or "adain" (feed-forward)
    DEFAULT_METHOD = "gatys"

    MAX_CONCURRENT_TASKS = 2
    TASK_RESULT_TTL = 3600

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key")
    MAX_CONTENT_LENGTH = MAX_UPLOAD_SIZE_MB * 1024 * 1024
