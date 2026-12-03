# Model Registry

## Available Models

### 1. EfficientNet-B3 Art Style Classifier ⭐ **LATEST**

**Status**: Production Ready ✅  
**Date Trained**: April 8, 2026  
**File**: `backend/training/checkpoints/efficientnet_art.pth`

#### Specifications
| Metric | Value |
|--------|-------|
| Architecture | EfficientNet-B3 |
| Input Size | 224×224 RGB |
| Output Classes | 24 art styles |
| Total Parameters | 11,496,512 |
| Model Size | ~46.8 MB |
| Best Val Accuracy | 60.7% |
| Best Epoch | 33/45 |
| Training Time | ~5 hours |
| GPU Used | NVIDIA RTX 3050 Laptop |

#### Training Data
- **Total Samples**: 62,022
- **Training**: 43,406 images
- **Validation**: 9,296 images
- **Test**: 9,320 images
- **Classes**: 24 art styles
- **Data Source**: WikiArt (balanced stratified splits)

#### Supported Art Styles
```python
[
    "Abstract_Expressionism",
    "Art_Nouveau_Modern",
    "Baroque",
    "Color_Field_Painting", 
    "Contemporary_Realism",
    "Cubism",
    "Early_Renaissance",
    "Expressionism",
    "Fauvism",
    "High_Renaissance",
    "Impressionism",
    "Mannerism_Late_Renaissance",
    "Minimalism",
    "Naive_Art_Primitivism",
    "New_Realism",
    "Northern_Renaissance",
    "Pointillism",
    "Pop_Art",
    "Post_Impressionism",
    "Realism",
    "Rococo",
    "Romanticism",
    "Symbolism",
    "Ukiyo_e"
]
```

#### Training Configuration
```python
Config = {
    "batch_size": 62,
    "image_size": 224,
    "optimizer": "AdamW",
    "scheduler": "LinearWarmupCosineAnneal",
    "mixed_precision": True,
    "augmentation": {
        "randomized_crop": (0.7, 1.0),
        "horizontal_flip": True,
        "color_jitter": {
            "brightness": 0.3,
            "contrast": 0.3,
            "saturation": 0.2,
            "hue": 0.05
        },
        "rotation": 15,
        "random_erasing": {"p": 0.15, "scale": (0.02, 0.12)}
    }
}
```

#### Loading the Model
```python
import torch
from torchvision import models

# Load pre-trained EfficientNet
model = models.efficientnet_b3(weights=None)

# Replace classifier for 24 classes
num_ftrs = model.classifier[1].in_features
model.classifier[1] = torch.nn.Linear(num_ftrs, 24)

# Load trained weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load("backend/training/checkpoints/efficientnet_art.pth"))
model = model.to(device)
model.eval()
```

#### Performance Metrics
- **Final Training Loss**: 1.6296
- **Final Validation Loss**: 1.4795
- **Final Training Accuracy**: 60.7%
- **Final Validation Accuracy**: 59.6%
- **Batches per Epoch**: 700 (43,406 ÷ 62)
- **Time per Epoch (Phase 3)**: ~2 minutes

#### Advantages
✅ Fast inference (EfficientNet-B3)  
✅ Competitive accuracy (60.7%)  
✅ 24 art style recognition  
✅ Optimized for mobile/edge  
✅ Recent training (2026)  

#### Use Cases
- Art style classification
- Artwork recommendation
- Content filtering
- Style transfer guidance

---

### 2. VGG19 Fine-tuned (Legacy) ⚠️ **ARCHIVED**

**Status**: Backed Up  
**Date Trained**: Previously  
**File**: `backend/training/checkpoints/old_vgg_backups/vgg19_art_finetuned.pth`

#### Specifications
| Metric | Value |
|--------|-------|
| Architecture | VGG19 (pretrained on ImageNet) |
| Input Size | Variable (typically 256×256) |
| Parameters | 144.6M |
| Model Size | ~140 MB |
| Primary Use | Feature extraction for style transfer |

#### Why Archived?
1. Much larger than EfficientNet (3x size)
2. Slower inference
3. Primarily used for feature extraction, not classification
4. Replaced by optimized EfficientNet-B3

#### Restore If Needed
```bash
# Copy from backup
cp backend/training/checkpoints/old_vgg_backups/vgg19_art_finetuned.pth \
   backend/training/checkpoints/
```

---

## Model Comparison

| Feature | EfficientNet-B3 | VGG19 |
|---------|---|---|
| **Size** | 46.8 MB | 140 MB |
| **Speed** | ⚡ Fast | 🐌 Slow |
| **Accuracy** | 60.7% | - |
| **Classes** | 24 | - |
| **Use-case** | Classification | Feature extraction |
| **Deploy** | ✅ Recommended | ⚠️ Legacy |

---

## Configuration Reference

### In `backend/config.py`
```python
# New EfficientNet classifier
Config.EFFICIENTNET_ART_CLASSIFIER_PATH 
  = "backend/training/checkpoints/efficientnet_art.pth"
Config.EFFICIENTNET_NUM_CLASSES = 24

# Legacy VGG model (still available)
Config.FINETUNED_VGG_PATH 
  = "backend/training/checkpoints/vgg19_art_finetuned.pth"
```

---

## Deployment Checklist

- [ ] ✅ EfficientNet model trained and saved
- [ ] ✅ Model validation on test set
- [ ] ⏳ API integration in Flask backend
- [ ] ⏳ UI update for style classification
- [ ] ⏳ Performance benchmarking
- [ ] ⏳ Documentation update

---

## Future Improvements

### Model Enhancements
1. **Vision Transformer (ViT)** - Better accuracy, similar speed
2. **ResNet-50** - Established baseline
3. **MobileNet-v3** - Edge deployment
4. **Model Ensemble** - Combine multiple architectures

### Training Enhancements  
1. **Wider dataset** - More art styles (50+)
2. **Balanced sampling** - Handle class imbalance better
3. **Augmentation strategies** - AutoAugment, RandAugment
4. **Transfer learning** - Pre-train on larger datasets

### Optimization
1. **Model quantization** - Reduce to 8-bit (INT8)
2. **Knowledge distillation** - Smaller student models
3. **ONNX export** - Cross-platform inference
4. **TensorRT optimization** - NVIDIA GPU optimization

---

**Last Updated**: April 8, 2026  
**Maintained By**: Neural Style Studio Team  
**License**: Check LICENSE file
