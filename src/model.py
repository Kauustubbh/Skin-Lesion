from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models

from src.config import MODEL_ARCH, MODEL_WEIGHTS_PATH, NUM_CLASSES


def load_model(
    arch: str = MODEL_ARCH,
    weights_path: str = MODEL_WEIGHTS_PATH,
    device: str = "cpu",
) -> nn.Module:
    """Instantiate ResNet50 or ConvNeXt-Tiny, load checkpoint weights, and set eval mode."""
    arch_key = arch.lower().strip()

    if arch_key == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    elif arch_key == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    else:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Expected 'resnet50' or 'convnext_tiny'."
        )

    checkpoint = Path(weights_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint.resolve()}")

    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model