"""
Grad-CAM engine — DenseNet-121 compatible.
Returns a PIL image of the heatmap overlaid on the original X-ray.
"""
import cv2
import numpy as np
import torch
from PIL import Image


def generate_gradcam(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    orig_img: Image.Image,
    target_layer_name: str,
    alpha: float = 0.45,
) -> Image.Image:
    """
    Args:
        model            : Loaded DenseNet-121 in eval mode.
        tensor           : Preprocessed input [1, 3, 224, 224] on the correct device.
        orig_img         : PIL image (used for final overlay at native resolution).
        target_layer_name: Dot-path string, e.g. 'features.denseblock4.denselayer16.conv2'.
        alpha            : Overlay blend factor (heatmap opacity).

    Returns:
        PIL.Image — RGB heatmap overlaid on the original image.
    """
    activations: list[torch.Tensor] = []
    gradients:   list[torch.Tensor] = []

    # ── Resolve the target layer by its dot-path name ─────────────────────────
    target_layer = _resolve_layer(model, target_layer_name)

    # ── Register hooks ─────────────────────────────────────────────────────────
    fwd_hook = target_layer.register_forward_hook(
        lambda _, __, out: activations.append(out)
    )
    bwd_hook = target_layer.register_full_backward_hook(
        lambda _, __, grad_out: gradients.append(grad_out[0])
    )

    # ── Forward pass ───────────────────────────────────────────────────────────
    model.zero_grad()
    logits = model(tensor)                       # [1, 2]
    pred_cls = logits.argmax(dim=1).item()

    # ── Backward pass for predicted class ──────────────────────────────────────
    logits[0, pred_cls].backward()

    # ── Remove hooks ───────────────────────────────────────────────────────────
    fwd_hook.remove()
    bwd_hook.remove()

    # ── Compute Grad-CAM weights (global average pool over spatial dims) ────────
    act  = activations[0].squeeze(0)            # [C, H, W]
    grad = gradients[0].squeeze(0)              # [C, H, W]
    weights = grad.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]

    # ── Weighted combination + ReLU ────────────────────────────────────────────
    cam = (weights * act).sum(dim=0)            # [H, W]
    cam = torch.relu(cam).cpu().detach().numpy()

    # ── Normalise to [0, 255] ──────────────────────────────────────────────────
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = (cam * 255).astype(np.uint8)

    # ── Resize cam to match original image ─────────────────────────────────────
    w, h   = orig_img.size
    cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)

    # ── Apply COLORMAP_JET (blue→green→red saliency) ───────────────────────────
    heatmap = cv2.applyColorMap(cam_up, cv2.COLORMAP_JET)  # BGR
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)      # → RGB

    # ── Blend with original ────────────────────────────────────────────────────
    orig_np  = np.array(orig_img.convert("RGB"))
    overlay  = (alpha * heatmap + (1 - alpha) * orig_np).astype(np.uint8)

    return Image.fromarray(overlay)


# ── Helper ─────────────────────────────────────────────────────────────────────
def _resolve_layer(model: torch.nn.Module, dot_path: str) -> torch.nn.Module:
    """Walks the model hierarchy using a dot-separated layer name string."""
    parts = dot_path.split(".")
    layer = model
    for p in parts:
        layer = getattr(layer, p)
    return layer
