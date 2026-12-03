from __future__ import annotations

import argparse
import base64
import gc
import io
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_ARCH,
    MODEL_WEIGHTS_PATH,
    TRIAGE_MAP,
    get_inference_transform,
)
from src.gradcam import GradCAM
from src.model import load_model

SECONDARY_ALERT_THRESHOLD = 0.15


class SkinLesionPredictor:
    """CPU inference engine combining Softmax classification, triage rules, and Grad-CAM."""

    def __init__(
        self,
        arch: str = MODEL_ARCH,
        weights_path: str = MODEL_WEIGHTS_PATH,
        device: str = "cpu",
    ) -> None:
        self.arch = arch.lower().strip()
        self.weights_path = weights_path
        self.device = device
        self.model = load_model(arch=self.arch, weights_path=self.weights_path, device=self.device)
        self.transform = get_inference_transform()
        self.gradcam = GradCAM(self.model, arch=self.arch)

    @staticmethod
    def _encode_png_base64(rgb_uint8: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb_uint8).save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _tensor_to_uint8_crop(tensor: torch.Tensor) -> np.ndarray:
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        rgb = tensor[0].detach().cpu().permute(1, 2, 0).numpy()
        return np.clip((rgb * std + mean) * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def _resolve_gradcam_index(gradcam_class: str | None, default_idx: int) -> int:
        if gradcam_class is None:
            return default_idx
        key = gradcam_class.lower().strip()
        if key not in CLASS_TO_IDX:
            raise ValueError(f"Unknown gradcam_class '{gradcam_class}'. Expected one of {CLASS_NAMES}.")
        return CLASS_TO_IDX[key]

    def predict(self, image: Image.Image, gradcam_class: str | None = None) -> dict:
        """Run inference and Grad-CAM on a PIL image and return structured triage results."""
        start_time = time.perf_counter()

        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        sorted_indices = np.argsort(probs)[::-1]
        ranked_classes = [
            {
                "code": CLASS_NAMES[idx],
                "name": CLASS_DESCRIPTIONS[CLASS_NAMES[idx]],
                "probability": round(float(probs[idx]), 6),
                "percentage": round(float(probs[idx]) * 100.0, 2),
            }
            for idx in sorted_indices
        ]

        top_idx = int(sorted_indices[0])
        top_code = CLASS_NAMES[top_idx]

        # Flag if mel or bcc exceeds secondary threshold even when a benign class ranks first
        secondary_alerts = []
        for high_risk_code in ("mel", "bcc"):
            if high_risk_code != top_code:
                hr_prob = float(probs[CLASS_TO_IDX[high_risk_code]])
                if hr_prob > SECONDARY_ALERT_THRESHOLD:
                    secondary_alerts.append({
                        "code": high_risk_code,
                        "name": CLASS_DESCRIPTIONS[high_risk_code],
                        "probability": round(hr_prob, 6),
                        "percentage": round(hr_prob * 100.0, 2),
                    })

        cam_idx = self._resolve_gradcam_index(gradcam_class, default_idx=top_idx)
        overlay_uint8, _ = self.gradcam.generate(tensor, target_class=cam_idx)
        crop_uint8 = self._tensor_to_uint8_crop(tensor)

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return {
            "arch": self.arch,
            "predicted_class": top_code,
            "predicted_name": CLASS_DESCRIPTIONS[top_code],
            "confidence": round(float(probs[top_idx]), 6),
            "confidence_pct": round(float(probs[top_idx]) * 100.0, 2),
            "triage": TRIAGE_MAP[top_code],
            "secondary_alerts": secondary_alerts,
            "ranked_probabilities": ranked_classes,
            "gradcam_class": CLASS_NAMES[cam_idx],
            "input_crop_b64": self._encode_png_base64(crop_uint8),
            "gradcam_overlay_b64": self._encode_png_base64(overlay_uint8),
            "latency_ms": latency_ms,
        }

    def close(self) -> None:
        self.gradcam.remove_hooks()


_PREDICTOR_CACHE: dict[tuple[str, str], SkinLesionPredictor] = {}


def get_predictor(
    arch: str = MODEL_ARCH,
    weights_path: str = MODEL_WEIGHTS_PATH,
) -> SkinLesionPredictor:
    """Return a cached CPU SkinLesionPredictor, keeping at most 1 model in RAM."""
    key = (arch.lower().strip(), str(weights_path))
    if key not in _PREDICTOR_CACHE:
        for old_predictor in _PREDICTOR_CACHE.values():
            old_predictor.close()
        _PREDICTOR_CACHE.clear()
        gc.collect()
        _PREDICTOR_CACHE[key] = SkinLesionPredictor(arch=key[0], weights_path=key[1], device="cpu")
    return _PREDICTOR_CACHE[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CPU skin lesion inference on an image.")
    parser.add_argument("image_path", nargs="?", help="Path to a dermoscopic image file.")
    parser.add_argument("--arch", default=MODEL_ARCH, help="Model architecture (convnext_tiny or resnet50).")
    parser.add_argument("--weights", default=MODEL_WEIGHTS_PATH, help="Path to .pth weights file.")
    parser.add_argument("--gradcam-class", default=None, help="Optional class code for Grad-CAM target.")
    args = parser.parse_args()

    if args.image_path:
        sample_img = Image.open(args.image_path)
    else:
        sample_img = Image.new("RGB", (300, 300), color=(215, 175, 150))
        ImageDraw.Draw(sample_img).ellipse((95, 95, 205, 205), fill=(75, 45, 35))

    predictor = get_predictor(arch=args.arch, weights_path=args.weights)
    # Warm up PyTorch CPU kernels once before timing steady-state latency
    _ = predictor.predict(sample_img, gradcam_class=args.gradcam_class)
    output = predictor.predict(sample_img, gradcam_class=args.gradcam_class)

    print(f"Architecture : {output['arch']}")
    print(f"Top Prediction: {output['predicted_class']} ({output['predicted_name']}) - {output['confidence_pct']}%")
    print(f"Triage Tier  : {output['triage']['priority']} ({output['triage']['action']})")
    if output["secondary_alerts"]:
        print(f"Secondary Alert (>15%): {output['secondary_alerts']}")
    print("Ranked Probabilities:")
    for item in output["ranked_probabilities"]:
        print(f"  {item['code']:<6} | {item['name']:<43} | {item['percentage']:>6.2f}%")
    print(f"Grad-CAM Target: {output['gradcam_class']} | Crop & Overlay Base64 Ready: True")
    print(f"CPU Latency  : {output['latency_ms']} ms")