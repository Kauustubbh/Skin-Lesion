from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """Grad-CAM visual explainer for ResNet50 and ConvNeXt-Tiny."""

    def __init__(self, model: nn.Module, arch: str) -> None:
        self.model = model
        self.model.eval()
        self.arch = arch.lower().strip()

        if self.arch == "resnet50":
            target_layer = self.model.layer4[-1]
        elif self.arch == "convnext_tiny":
            target_layer = self.model.features[-1]
        else:
            raise ValueError(
                f"Unsupported architecture '{arch}'. Expected 'resnet50' or 'convnext_tiny'."
            )

        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (overlay_uint8_hwc, normalized_heatmap_hw) for target_class."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        x = input_tensor.to(device).detach().requires_grad_(True)

        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            if target_class is None:
                target_class = int(logits.argmax(dim=1).item())

            self.model.zero_grad(set_to_none=True)
            logits[0, target_class].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        # Global-average-pool gradients across 7x7 spatial map: (1, C, 1, 1)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)

        heatmap = cam.squeeze().cpu().numpy()
        h_min, h_max = float(heatmap.min()), float(heatmap.max())
        if h_max - h_min > 1e-8:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        # Un-normalize input tensor back to uint8 (224, 224, 3) RGB crop
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        rgb = x[0].detach().cpu().permute(1, 2, 0).numpy()
        rgb = np.clip((rgb * std + mean) * 255.0, 0, 255).astype(np.uint8)

        # Apply jet colormap and blend (60% RGB crop + 40% colored heatmap)
        cmap = matplotlib.colormaps["jet"]
        colored_heatmap = (cmap(heatmap)[:, :, :3] * 255.0).astype(np.uint8)
        overlay = np.clip(
            0.6 * rgb.astype(np.float32) + 0.4 * colored_heatmap.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)

        return overlay, heatmap

    def remove_hooks(self) -> None:
        if getattr(self, "_fwd_handle", None) is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None
        if getattr(self, "_bwd_handle", None) is not None:
            self._bwd_handle.remove()
            self._bwd_handle = None

    def __del__(self) -> None:
        self.remove_hooks()