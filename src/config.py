import os
from torchvision import transforms

# Locked 7-class alphabetical contract (matches 01_eda, 02_training, 02b_convnext_training)
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

CLASS_DESCRIPTIONS = {
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_inference_transform() -> transforms.Compose:
    """Deterministic preprocessing pipeline shared across evaluation and inference."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# 3-tier clinical triage mapping
TRIAGE_MAP = {
    "mel": {
        "priority": "High Priority",
        "risk_level": "high",
        "action": "Urgent dermatologist evaluation and dermoscopic/biopsy review recommended.",
    },
    "bcc": {
        "priority": "High Priority",
        "risk_level": "high",
        "action": "Prompt dermatologist evaluation recommended.",
    },
    "akiec": {
        "priority": "Elevated Priority",
        "risk_level": "elevated",
        "action": "Scheduled specialist review recommended for pre-malignant assessment.",
    },
    "bkl": {
        "priority": "Routine Review",
        "risk_level": "routine",
        "action": "Routine clinical monitoring; seek review if lesion changes in size, shape, or color.",
    },
    "nv": {
        "priority": "Routine Review",
        "risk_level": "routine",
        "action": "Routine clinical monitoring; seek review if lesion changes in size, shape, or color.",
    },
    "df": {
        "priority": "Routine Review",
        "risk_level": "routine",
        "action": "Routine clinical monitoring; seek review if lesion changes in size, shape, or color.",
    },
    "vasc": {
        "priority": "Routine Review",
        "risk_level": "routine",
        "action": "Routine clinical monitoring; seek review if lesion changes in size, shape, or color.",
    },
}

# Environment-driven active model settings (hot-swappable without code edits)
MODEL_ARCH = os.getenv("MODEL_ARCH", "convnext_tiny")
MODEL_WEIGHTS_PATH = os.getenv("MODEL_WEIGHTS_PATH", "models/convnext_tiny_best.pth")