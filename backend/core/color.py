import numpy as np
from PIL import Image


def rgb_to_ycbcr(img_rgb: np.ndarray) -> np.ndarray:
    xform = np.array([
        [0.299, 0.587, 0.114],
        [-0.169, -0.331, 0.500],
        [0.500, -0.419, -0.081],
    ])
    ycbcr = img_rgb.dot(xform.T)
    ycbcr[:, :, [1, 2]] += 0.5
    return ycbcr


def ycbcr_to_rgb(img_ycbcr: np.ndarray) -> np.ndarray:
    xform_inv = np.array([
        [1.0, 0.0, 1.402],
        [1.0, -0.344, -0.714],
        [1.0, 1.772, 0.0],
    ])
    rgb = img_ycbcr.copy()
    rgb[:, :, [1, 2]] -= 0.5
    rgb = rgb.dot(xform_inv.T)
    return np.clip(rgb, 0, 1)


def extract_luminance(img: Image.Image) -> np.ndarray:
    rgb = np.array(img).astype(np.float32) / 255.0
    ycbcr = rgb_to_ycbcr(rgb)
    return ycbcr[:, :, 0]


def apply_color_preservation(
    stylized_rgb: np.ndarray,
    original_rgb: np.ndarray,
) -> np.ndarray:
    original_ycbcr = rgb_to_ycbcr(original_rgb)
    stylized_ycbcr = rgb_to_ycbcr(stylized_rgb)

    # Keep stylized luminance, use original chrominance
    combined = original_ycbcr.copy()
    combined[:, :, 0] = stylized_ycbcr[:, :, 0]

    return ycbcr_to_rgb(combined)


def prepare_luminance_transfer(
    content_img: Image.Image,
    style_img: Image.Image,
) -> tuple:
    content_rgb = np.array(content_img).astype(np.float32) / 255.0
    style_rgb = np.array(style_img).astype(np.float32) / 255.0

    content_y = extract_luminance(content_img)
    style_y = extract_luminance(style_img)

    # Replicate single channel to 3 channels for VGG19 compatibility
    content_3ch = np.stack([content_y] * 3, axis=-1)
    style_3ch = np.stack([style_y] * 3, axis=-1)

    content_lum_img = Image.fromarray((content_3ch * 255).astype(np.uint8))
    style_lum_img = Image.fromarray((style_3ch * 255).astype(np.uint8))

    return content_lum_img, style_lum_img, content_rgb
