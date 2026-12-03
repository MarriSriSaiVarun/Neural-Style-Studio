import os
import uuid
from pathlib import Path
from flask import Blueprint, request, jsonify, send_file
from PIL import Image
import io

from api.schemas import StyleTransferRequest
from core.style_transfer import StyleTransferParams
from tasks.task_manager import task_manager
from tasks.task_status import TaskState
from styles.preset_manager import PresetManager

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config

api_bp = Blueprint("api", __name__, url_prefix="/api")
preset_manager = PresetManager()


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _save_upload(file, upload_dir: Path) -> dict:
    if not file or not file.filename:
        return {"error": "No file provided"}
    if not _allowed_file(file.filename):
        return {"error": f"Invalid file type. Allowed: {Config.ALLOWED_EXTENSIONS}"}

    ext = file.filename.rsplit(".", 1)[1].lower()
    image_id = str(uuid.uuid4())
    filename = f"{image_id}.{ext}"
    filepath = upload_dir / filename

    upload_dir.mkdir(parents=True, exist_ok=True)
    file.save(str(filepath))

    try:
        img = Image.open(str(filepath))
        w, h = img.size
    except Exception:
        filepath.unlink(missing_ok=True)
        return {"error": "Invalid image file"}

    return {"image_id": image_id, "filename": filename, "size": [h, w], "path": str(filepath)}


@api_bp.route("/upload/content", methods=["POST"])
def upload_content():
    file = request.files.get("image")
    result = _save_upload(file, Config.CONTENT_UPLOAD_DIR)
    if "error" in result:
        return jsonify(result), 400
    return jsonify({
        "image_id": result["image_id"],
        "filename": result["filename"],
        "size": result["size"],
    })


@api_bp.route("/upload/style", methods=["POST"])
def upload_style():
    file = request.files.get("image")
    result = _save_upload(file, Config.STYLE_UPLOAD_DIR)
    if "error" in result:
        return jsonify(result), 400
    return jsonify({
        "style_id": result["image_id"],
        "filename": result["filename"],
    })


@api_bp.route("/styles/presets", methods=["GET"])
def list_presets():
    return jsonify({"presets": preset_manager.list_presets()})


@api_bp.route("/styles/presets/<preset_id>/thumbnail", methods=["GET"])
def get_preset_thumbnail(preset_id: str):
    preset = preset_manager.get_preset(preset_id)
    if preset is None:
        return jsonify({"error": "Preset not found"}), 404

    path = preset_manager.get_preset_path(preset_id)
    if path is None or not Path(path).exists():
        return jsonify({"error": "Preset image not found"}), 404

    # Generate a small thumbnail
    img = Image.open(path)
    img.thumbnail((300, 300), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return send_file(buf, mimetype="image/jpeg")


@api_bp.route("/models/status", methods=["GET"])
def model_status():
    """Check which trained models are available."""
    from core.adain_transfer import is_adain_available
    from core.art_classifier import is_classifier_available
    return jsonify({
        "gatys": True,  # Always available (uses pretrained VGG19)
        "adain": is_adain_available(),
        "finetuned_vgg": Config.FINETUNED_VGG_PATH.exists(),
        "art_classifier": is_classifier_available(),
    })


@api_bp.route("/classify", methods=["POST"])
def classify_image():
    """Classify an uploaded image's art style using EfficientNet-B3."""
    from core.art_classifier import classify_art_style

    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"error": "No image provided"}), 400
    if not _allowed_file(file.filename):
        return jsonify({"error": f"Invalid file type. Allowed: {Config.ALLOWED_EXTENSIONS}"}), 400

    # Save temporarily
    import tempfile
    ext = file.filename.rsplit(".", 1)[1].lower()
    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False, dir=str(Config.CONTENT_UPLOAD_DIR)) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        result = classify_art_style(tmp_path)
        if result is None:
            return jsonify({"error": "Art classifier model not available"}), 503
        if "error" in result:
            return jsonify(result), 500
        return jsonify(result)
    finally:
        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)


@api_bp.route("/classify/<image_id>", methods=["GET"])
def classify_uploaded_image(image_id: str):
    """Classify an already-uploaded content image's art style."""
    from core.art_classifier import classify_art_style

    content_files = list(Config.CONTENT_UPLOAD_DIR.glob(f"{image_id}.*"))
    if not content_files:
        return jsonify({"error": "Image not found"}), 404

    result = classify_art_style(str(content_files[0]))
    if result is None:
        return jsonify({"error": "Art classifier model not available"}), 503
    if "error" in result:
        return jsonify(result), 500
    return jsonify(result)


@api_bp.route("/transfer", methods=["POST"])
def start_transfer():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    req = StyleTransferRequest(
        content_image_id=data.get("content_image_id", ""),
        preset_id=data.get("preset_id"),
        custom_style_id=data.get("custom_style_id"),
        image_size=data.get("image_size", 256),
        num_iterations=data.get("num_iterations", 300),
        style_weight=data.get("style_weight"),
        content_weight=data.get("content_weight", 1.0),
        tv_weight=data.get("tv_weight"),
        preserve_color=data.get("preserve_color", False),
        init_method=data.get("init_method", "content"),
        style_layer_weights=data.get("style_layer_weights"),
        method=data.get("method", Config.DEFAULT_METHOD),
        style_strength=data.get("style_strength", 1.0),
    )

    errors = req.validate()
    if errors:
        return jsonify({"errors": errors}), 400

    # Resolve content image path
    content_dir = Config.CONTENT_UPLOAD_DIR
    content_files = list(content_dir.glob(f"{req.content_image_id}.*"))
    if not content_files:
        return jsonify({"error": "Content image not found"}), 404
    content_path = str(content_files[0])

    # Resolve style image path
    if req.preset_id:
        style_path = preset_manager.get_preset_path(req.preset_id)
        if style_path is None:
            return jsonify({"error": "Preset style not found"}), 404

        # Apply dynamic weight scaling from preset
        if req.style_weight is None or req.tv_weight is None:
            weights = preset_manager.get_recommended_weights(req.preset_id)
            if req.style_weight is None:
                req.style_weight = weights.get("style_weight", Config.DEFAULT_STYLE_WEIGHT)
            if req.tv_weight is None:
                req.tv_weight = weights.get("tv_weight", Config.DEFAULT_TV_WEIGHT)
    else:
        style_dir = Config.STYLE_UPLOAD_DIR
        style_files = list(style_dir.glob(f"{req.custom_style_id}.*"))
        if not style_files:
            return jsonify({"error": "Custom style image not found"}), 404
        style_path = str(style_files[0])
        if req.style_weight is None:
            req.style_weight = Config.DEFAULT_STYLE_WEIGHT
        if req.tv_weight is None:
            req.tv_weight = Config.DEFAULT_TV_WEIGHT

    # Generate output path
    task_id_preview = str(uuid.uuid4())
    output_path = str(Config.OUTPUT_DIR / f"{task_id_preview}.png")

    params = StyleTransferParams(
        content_path=content_path,
        style_path=style_path,
        output_path=output_path,
        image_size=req.image_size,
        num_iterations=req.num_iterations,
        style_weight=req.style_weight,
        content_weight=req.content_weight,
        tv_weight=req.tv_weight,
        preserve_color=req.preserve_color,
        style_layer_weights=req.style_layer_weights,
        init_method=req.init_method,
        method=req.method,
        style_strength=req.style_strength,
    )

    task_id = task_manager.submit_task(params)

    return jsonify({
        "task_id": task_id,
        "status": "pending",
        "poll_url": f"/api/transfer/{task_id}/status",
    }), 202


@api_bp.route("/transfer/<task_id>/status", methods=["GET"])
def get_transfer_status(task_id: str):
    status = task_manager.get_status(task_id)
    if status is None:
        return jsonify({"error": "Task not found"}), 404
    return jsonify(status.to_dict())


@api_bp.route("/results/<task_id>", methods=["GET"])
def download_result(task_id: str):
    status = task_manager.get_status(task_id)
    if status is None:
        return jsonify({"error": "Task not found"}), 404
    if status.state != TaskState.COMPLETED:
        return jsonify({"error": "Task not yet completed", "state": status.state.value}), 409
    if not status.result_path or not Path(status.result_path).exists():
        return jsonify({"error": "Result file not found"}), 404
    return send_file(status.result_path, mimetype="image/png", as_attachment=True,
                     download_name=f"stylized_{task_id[:8]}.png")


@api_bp.route("/transfer/<task_id>/cancel", methods=["POST"])
def cancel_transfer(task_id: str):
    success = task_manager.cancel_task(task_id)
    if success:
        return jsonify({"message": "Task cancelled"})
    return jsonify({"error": "Task not found or already completed"}), 404


@api_bp.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": f"File too large. Max {Config.MAX_UPLOAD_SIZE_MB}MB"}), 413
