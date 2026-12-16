from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image


def generate_visualization(
    original_image,
    heatmap,
    class_name,
    confidence,
    output_dir="outputs",
    method_name="Custom Grad-CAM"
):
    """Generate and save Grad-CAM visualizations."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert original image to NumPy
    original = np.asarray(
        original_image.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    width, height = original_image.size

    # Resize patch heatmap to original image size
    heatmap_image = Image.fromarray(
        heatmap.astype(np.float32)
    )

    resized_heatmap = heatmap_image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    resized_heatmap = np.clip(
        np.asarray(resized_heatmap),
        0,
        1
    )

    # Apply color map
    colored_heatmap = plt.get_cmap("jet")(
        resized_heatmap
    )[:, :, :3]

    # Blend heatmap with original image
    alpha = 0.45

    overlay = (
        (1 - alpha) * original
        + alpha * colored_heatmap
    )

    overlay = np.clip(overlay, 0, 1)

    # Save individual outputs
    plt.imsave(
        output_dir / "heatmap.png",
        resized_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    plt.imsave(
        output_dir / "overlay.png",
        overlay
    )

    np.save(
        output_dir / "patch_heatmap.npy",
        heatmap
    )

    # Create combined visualization
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        resized_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[1].set_title(method_name)

    axes[2].imshow(overlay)
    axes[2].set_title(f"{method_name} Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Prediction: {class_name} | "
        f"Confidence: {confidence:.2f}%",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "visualization.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Visualizations saved successfully!")
