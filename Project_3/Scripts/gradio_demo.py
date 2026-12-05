"""Local Gradio demo for FloodNet semantic segmentation and flood impact scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Default to the available ResNet-34 run with the best validation mIoU.
DEFAULT_CHECKPOINT = PROJECT_ROOT / "Model_Checkpoints" / "resnet34_lr1e-04" / "best.pt"
# These inference settings match the notebook's whole-image evaluation pipeline.
TILE = 512
STRIDE = 384
INFERENCE_BATCH_SIZE = 8
# Normalize RGB input with the same ImageNet statistics used during training.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Keep class order and colors identical to the notebook: model channel i maps to
# CLASS_NAMES[i], and the corresponding palette entry is used for visualization.
CLASS_COLORS = {
    "background": (0, 0, 0),
    "building-flooded": (255, 0, 0),
    "building-non-flooded": (180, 120, 120),
    "road-flooded": (160, 150, 20),
    "road-non-flooded": (140, 140, 140),
    "water": (61, 230, 250),
    "tree": (0, 82, 255),
    "vehicle": (255, 0, 245),
    "pool": (255, 235, 0),
    "grass": (4, 250, 7),
}
CLASS_NAMES = list(CLASS_COLORS)
PALETTE = np.asarray(list(CLASS_COLORS.values()), dtype=np.uint8)
FLOODED_IDS = np.array([CLASS_NAMES.index(name) for name in ("building-flooded", "road-flooded", "water")])
BACKGROUND_ID = CLASS_NAMES.index("background")


def select_device() -> torch.device:
    # Prefer an available accelerator, while keeping CPU inference supported.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_model() -> torch.nn.Module:
    # The checkpoint contains all model weights, so no ImageNet weights need downloading.
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=len(CLASS_NAMES),
        activation=None,
    )


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    model = make_model()
    try:
        # Best checkpoints store weights under "state_dict"; weights_only avoids
        # unpickling any unrelated Python objects from the checkpoint file.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint["state_dict"]
        model.load_state_dict(state_dict)
    except Exception as exc:
        raise RuntimeError(f"Could not load compatible model weights from {checkpoint_path}: {exc}") from exc
    model.to(device)
    model.eval()
    return model


def sliding_positions(length: int, window: int = TILE, stride: int = STRIDE) -> list[int]:
    # Add a final tile flush with the far edge so every pixel is covered, even
    # when the image dimensions are not an exact multiple of the stride.
    if length <= window:
        return [0]
    positions = list(range(0, length - window + 1, stride))
    if positions[-1] != length - window:
        positions.append(length - window)
    return positions


def image_tensor_array(image: Image.Image) -> np.ndarray:
    """Convert an RGB tile to the normalized CHW layout expected by PyTorch."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return ((array - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


@torch.inference_mode()
def predict_mask(model: torch.nn.Module, image: Image.Image, device: torch.device) -> np.ndarray:
    """Predict class IDs at the notebook's half-resolution inference scale."""
    original = image.convert("RGB")
    width, height = original.size
    # Training and evaluation used images reduced by half before extracting tiles.
    scaled = original.resize((max(1, width // 2), max(1, height // 2)), Image.Resampling.BILINEAR)
    array = np.asarray(scaled)
    scaled_h, scaled_w = array.shape[:2]
    pad_w, pad_h = max(0, TILE - scaled_w), max(0, TILE - scaled_h)
    if pad_w or pad_h:
        # Small uploads need one full model tile. Reflect padding avoids adding a
        # hard black border; one-pixel dimensions fall back to edge replication.
        mode = "reflect" if min(scaled_h, scaled_w) > 1 else "edge"
        array = np.pad(array, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    padded = Image.fromarray(array)
    padded_w, padded_h = padded.size
    coordinates = [
        (y, x)
        for y in sliding_positions(padded_h)
        for x in sliding_positions(padded_w)
    ]
    crops = [
        image_tensor_array(padded.crop((x, y, x + TILE, y + TILE)))
        for y, x in coordinates
    ]

    # Overlapping windows are combined in logit space before argmax, matching
    # the evaluation notebook and reducing seams at the tile boundaries.
    logits_sum = np.zeros((len(CLASS_NAMES), padded_h, padded_w), dtype=np.float32)
    counts = np.zeros((padded_h, padded_w), dtype=np.float32)
    for start in range(0, len(crops), INFERENCE_BATCH_SIZE):
        batch = torch.from_numpy(np.stack(crops[start : start + INFERENCE_BATCH_SIZE])).to(device)
        logits = model(batch).float().cpu().numpy()
        for tile_logits, (y, x) in zip(logits, coordinates[start : start + INFERENCE_BATCH_SIZE]):
            logits_sum[:, y : y + TILE, x : x + TILE] += tile_logits
            counts[y : y + TILE, x : x + TILE] += 1
    # Remove any temporary padding and return integer class IDs at half scale.
    mask = (logits_sum / np.maximum(counts, 1))[..., :scaled_h, :scaled_w].argmax(axis=0).astype(np.uint8)
    return mask


def render_results(upload: Image.Image | None, model: torch.nn.Module, device: torch.device):
    """Run inference and return the two visualizations, score text, and legend."""
    if upload is None:
        raise gr.Error("Upload an aerial image to generate a segmentation.")
    try:
        image = upload.convert("RGB")
        mask = predict_mask(model, image, device)
    except Exception as exc:
        raise gr.Error(f"Could not process this image: {exc}") from exc

    # Nearest-neighbor enlargement keeps class boundaries crisp at display size.
    mask_image = Image.fromarray(PALETTE[mask], mode="RGB").resize(image.size, Image.Resampling.NEAREST)
    # Blend the class colors over the original photo so both context and labels
    # remain visible; the separate mask output shows the solid class colors.
    overlay = Image.blend(image, mask_image, alpha=0.45)

    # As in the notebook, exclude background from the denominator. Water is
    # counted as flooded along with flooded-building and flooded-road classes.
    valid = mask != BACKGROUND_ID
    denominator = int(valid.sum())
    if denominator == 0:
        # A fully background prediction has no valid pixels for the score ratio.
        score = "**Estimated flooded area:** undefined (no non-background pixels predicted)"
    else:
        percent_flooded = 100.0 * float(np.isin(mask[valid], FLOODED_IDS).sum()) / denominator
        # Match the notebook's category cutoffs: <10% low, 10–<30% moderate,
        # and >=30% high.
        if percent_flooded < 10.0:
            category = "Low"
        elif percent_flooded < 30.0:
            category = "Moderate"
        else:
            category = "High"
        score = f"**Estimated flooded area:** {percent_flooded:.2f}% of non-background pixels  \n**Impact category:** {category}"

    legend = "  ".join(
        f'<span style="display:inline-block;width:12px;height:12px;background:rgb{color};margin-right:4px"></span>{name}'
        for name, color in CLASS_COLORS.items()
    )
    return overlay, mask_image, score, legend


def build_app(model: torch.nn.Module, device: torch.device) -> gr.Blocks:
    """Create the interactive page; the already-loaded model is reused per upload."""
    with gr.Blocks(title="FloodNet Flood Impact Demo") as app:
        gr.Markdown(
            "# FloodNet Flood Impact Demo\n"
            "Upload post-flood aerial imagery for a 10-class U-Net segmentation and an estimated flooded-area score. "
            "The score is a model estimate, not a ground-truth measurement."
        )
        with gr.Row():
            input_image = gr.Image(type="pil", image_mode="RGB", label="Aerial image")
            with gr.Column():
                overlay_output = gr.Image(type="pil", label="Segmentation overlay")
                mask_output = gr.Image(type="pil", label="Class mask")
        gr.Markdown("### Flood impact estimate")
        score_output = gr.Markdown()
        gr.Markdown("### Class legend")
        legend_output = gr.HTML()
        submit = gr.Button("Analyze image", variant="primary")
        # Keep inference behind an explicit action so selecting a large upload
        # does not unexpectedly start a potentially lengthy prediction.
        submit.click(
            fn=lambda image: render_results(image, model, device),
            inputs=input_image,
            outputs=[overlay_output, mask_output, score_output, legend_output],
        )
    return app


def main() -> None:
    """Parse launch options, initialize inference once, then serve the UI."""
    parser = argparse.ArgumentParser(description=__doc__)
    # The defaults bind only to localhost; users can override the checkpoint or
    # port when launching the demo from a terminal.
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Path to a compatible best.pt checkpoint")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: localhost only)")
    parser.add_argument("--port", type=int, default=7860, help="Local web server port")
    args = parser.parse_args()

    device = select_device()
    try:
        model = load_model(args.checkpoint.expanduser().resolve(), device)
    except (FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Loaded {args.checkpoint} on {device}")
    build_app(model, device).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
