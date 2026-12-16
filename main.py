import argparse
from pathlib import Path

import torch
import numpy as np

from model import (
    load_model,
    preprocess_image,
    predict
)

from gradcam import ViTGradCAM
from visualization import generate_visualization
from validation import validate_heatmap


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Custom Vision Transformer "
            "Model Visualization"
        )
    )

    parser.add_argument(
        "--image",
        default="images/input.jpg",
        help="Path to the input image"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="cpu"
    )

    parser.add_argument(
        "--method",
        choices=["gradcam", "gradxact"],
        default="gradcam"
    )

    parser.add_argument(
        "--layer",
        type=int,
        choices=[-1, -2],
        default=-2
    )

    parser.add_argument(
        "--output",
        default="outputs"
    )

    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--skip-validation",
        action="store_true"
    )

    args = parser.parse_args()

    if not Path(args.image).is_file():
        parser.error(
            f"Image not found: {args.image}"
        )

    if not 0 < args.mask_ratio < 1:
        parser.error(
            "Mask ratio must be between 0 and 1."
        )

    if args.device == "auto":

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    elif args.device == "cuda":

        if not torch.cuda.is_available():
            parser.error(
                "CUDA is not available. Use CPU."
            )

        device = torch.device("cuda")

    else:

        device = torch.device("cpu")

    method_name = (
        "Custom Grad-CAM"
        if args.method == "gradcam"
        else "Gradient x Activation"
    )

    block_number = 13 + args.layer

    display_name = (
        f"{method_name} - Block {block_number}"
    )

    output_dir = Path(args.output)

    print("=" * 60)
    print("DETECT TECHNOLOGIES")
    print("VISION TRANSFORMER MODEL VISUALIZATION")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Input image: {args.image}")
    print(f"Method: {method_name}")
    print(f"Transformer block: {block_number}")

    print("\nLoading pretrained ViT-B/16...")

    model, class_names = load_model(device)

    print("Model loaded successfully!")

    original_image, input_tensor = preprocess_image(
        args.image,
        device
    )

    class_index, class_name, confidence = predict(
        model,
        input_tensor,
        class_names
    )

    print("\n--- Classification Results ---")
    print(f"Predicted class: {class_name}")
    print(f"Class index: {class_index}")
    print(f"Confidence: {confidence:.2f}%")

    print("\n--- Generating Visualization ---")

    cam_engine = ViTGradCAM(
        model,
        layer_index=args.layer
    )

    try:

        heatmap, _ = cam_engine.generate(
            input_tensor,
            class_index,
            method=args.method
        )

    finally:

        cam_engine.close()

    if not np.isfinite(heatmap).all():
        raise RuntimeError(
            "Heatmap contains invalid values."
        )

    print(f"Heatmap shape: {heatmap.shape}")
    print(f"Heatmap minimum: {heatmap.min():.4f}")
    print(f"Heatmap maximum: {heatmap.max():.4f}")

    if np.ptp(heatmap) <= 1e-8:

        print(
            "Warning: Heatmap has no spatial variation."
        )

    generate_visualization(
        original_image,
        heatmap,
        class_name,
        confidence,
        output_dir=output_dir,
        method_name=display_name
    )

    if not args.skip_validation:

        validate_heatmap(
            model=model,
            input_tensor=input_tensor,
            heatmap=heatmap,
            class_index=class_index,
            class_name=class_name,
            mask_ratio=args.mask_ratio,
            random_trials=5,
            output_dir=output_dir
        )

    print("\n--- Generated Output Files ---")

    print(output_dir / "heatmap.png")
    print(output_dir / "overlay.png")
    print(output_dir / "visualization.png")
    print(output_dir / "patch_heatmap.npy")

    if not args.skip_validation:

        print(output_dir / "validation.json")

    print("\nProject execution completed successfully!")


if __name__ == "__main__":
    main()
