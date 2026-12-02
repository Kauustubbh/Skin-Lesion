from __future__ import annotations

import base64
import io
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from src.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    MODEL_ARCH,
    MODEL_WEIGHTS_PATH,
)
from src.inference import get_predictor

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

KNOWN_MODELS = [
    {
        "arch": "convnext_tiny",
        "weights_path": "models/convnext_tiny_best.pth",
        "label": "ConvNeXt-Tiny — 77.79% Test / 76.9% Val Acc (Default)",
        "short_name": "ConvNeXt-Tiny (Model 2)",
    },
    {
        "arch": "resnet50",
        "weights_path": "models/baseline_resnet50.pth",
        "label": "ResNet50 Baseline — 68.67% Test / 69.1% Val Acc",
        "short_name": "ResNet50 (Model 1 Baseline)",
    },
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit


def discover_available_models() -> list[dict[str, str]]:
    """Return only checkpoints present on disk so missing .pth files never break the UI."""
    available: list[dict[str, str]] = []
    seen_arches: set[str] = set()

    # Include custom env-configured checkpoint first if it points to a custom path
    env_arch = MODEL_ARCH.lower().strip()
    env_weights = Path(MODEL_WEIGHTS_PATH)
    if env_weights.is_file() and all(
        Path(m["weights_path"]).resolve() != env_weights.resolve() for m in KNOWN_MODELS
    ):
        available.append({
            "arch": env_arch,
            "weights_path": str(env_weights),
            "label": f"{env_arch} — Custom Env Checkpoint ({env_weights.name})",
            "short_name": env_arch,
        })
        seen_arches.add(env_arch)

    for entry in KNOWN_MODELS:
        if Path(entry["weights_path"]).is_file():
            available.append(entry)
            seen_arches.add(entry["arch"])

    return available


def _is_allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _validate_and_load_rgb(raw_bytes: bytes) -> tuple[Image.Image, str]:
    """Verify image integrity in-memory and return (RGB PIL Image, data-URI base64 string)."""
    try:
        probe = Image.open(io.BytesIO(raw_bytes))
        probe.verify()
        rgb_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Uploaded file is not a valid or readable image.") from exc

    # Re-encode lossless PNG in memory for stateless form caching across model/Grad-CAM switches
    buf = io.BytesIO()
    rgb_image.save(buf, format="PNG")
    b64_payload = base64.b64encode(buf.getvalue()).decode("ascii")
    return rgb_image, f"data:image/png;base64,{b64_payload}"


def _decode_cached_b64(cached_b64: str) -> tuple[Image.Image, str]:
    """Decode a previously uploaded data-URI base64 image from the hidden form field."""
    payload = cached_b64.split(",", 1)[1] if "," in cached_b64 else cached_b64
    raw_bytes = base64.b64decode(payload)
    return _validate_and_load_rgb(raw_bytes)


def _resolve_model_choice(
    requested_arch: str | None, available_models: list[dict[str, str]]
) -> dict[str, str]:
    if not available_models:
        raise FileNotFoundError(
            "No model checkpoints found in models/. Place convnext_tiny_best.pth or baseline_resnet50.pth in models/."
        )

    lookup = {m["arch"]: m for m in available_models}
    if requested_arch and requested_arch.lower().strip() in lookup:
        return lookup[requested_arch.lower().strip()]

    default_arch = MODEL_ARCH.lower().strip()
    if default_arch in lookup:
        return lookup[default_arch]

    return available_models[0]


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err: RequestEntityTooLarge):
    available_models = discover_available_models()
    default_arch = available_models[0]["arch"] if available_models else MODEL_ARCH
    return (
        render_template(
            "index.html",
            available_models=available_models,
            selected_arch=default_arch,
            selected_gradcam_class="auto",
            class_names=CLASS_NAMES,
            class_descriptions=CLASS_DESCRIPTIONS,
            cached_image_b64="",
            result=None,
            error="Uploaded image exceeds the 10 MB maximum file size limit.",
        ),
        413,
    )


@app.route("/health", methods=["GET"])
def health():
    available = discover_available_models()
    return jsonify({
        "status": "ok" if available else "degraded",
        "available_models": [m["arch"] for m in available],
    })


@app.route("/", methods=["GET", "POST"])
def index():
    available_models = discover_available_models()
    default_choice = (
        _resolve_model_choice(None, available_models) if available_models else None
    )

    selected_arch = (
        request.form.get("arch")
        or (default_choice["arch"] if default_choice else MODEL_ARCH)
    ).lower().strip()
    selected_gradcam_class = (request.form.get("gradcam_class") or "auto").lower().strip()
    cached_image_b64 = (request.form.get("cached_image_b64") or "").strip()

    result = None
    error = None

    if not available_models:
        error = (
            "No trained .pth checkpoints were detected in models/. "
            "Download convnext_tiny_best.pth and/or baseline_resnet50.pth into models/ and refresh."
        )

    if request.method == "POST" and available_models:
        try:
            model_entry = _resolve_model_choice(selected_arch, available_models)
            selected_arch = model_entry["arch"]

            uploaded_file = request.files.get("image")
            has_new_upload = bool(uploaded_file and uploaded_file.filename)

            if has_new_upload:
                if not _is_allowed_filename(uploaded_file.filename):
                    raise ValueError(
                        "Unsupported file format. Please upload a PNG, JPG, JPEG, BMP, or WEBP dermoscopic image."
                    )
                raw_bytes = uploaded_file.read()
                if not raw_bytes:
                    raise ValueError("Uploaded file is empty.")
                pil_image, cached_image_b64 = _validate_and_load_rgb(raw_bytes)
            elif cached_image_b64:
                pil_image, cached_image_b64 = _decode_cached_b64(cached_image_b64)
            else:
                raise ValueError("Please select a dermoscopic image before running screening analysis.")

            cam_target = None if selected_gradcam_class == "auto" else selected_gradcam_class
            predictor = get_predictor(
                arch=model_entry["arch"],
                weights_path=model_entry["weights_path"],
            )
            result = predictor.predict(pil_image, gradcam_class=cam_target)
            result["model_short_name"] = model_entry["short_name"]

        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        available_models=available_models,
        selected_arch=selected_arch,
        selected_gradcam_class=selected_gradcam_class,
        class_names=CLASS_NAMES,
        class_descriptions=CLASS_DESCRIPTIONS,
        cached_image_b64=cached_image_b64,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)