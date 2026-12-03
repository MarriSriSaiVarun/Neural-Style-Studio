import os
import sys
import logging
from pathlib import Path

# Ensure backend directory is in Python path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from flask import Flask, jsonify
from flask_cors import CORS

from config import Config
from api.routes import api_bp


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)

    os.makedirs(Config.CONTENT_UPLOAD_DIR, exist_ok=True)
    os.makedirs(Config.STYLE_UPLOAD_DIR, exist_ok=True)
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    app.register_blueprint(api_bp)

    CORS(app, resources={r"/api/*": {"origins": "*"}})

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    @app.route("/health")
    def health():
        from core.device import DEVICE
        return jsonify({
            "status": "ok",
            "device": str(DEVICE),
            "cuda_available": torch.cuda.is_available(),
        })

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, host="0.0.0.0", port=5000)
