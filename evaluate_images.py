import json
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

    device = torch.device("cpu")

    image_dir = Path("images")
    output_root = Path("evaluation")

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    image_paths = sorted([
        path for path in image_dir.iterdir()
        if path.suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".webp"
        )
    ])

    if not image_paths:
        raise FileNotFoundError(
            "No images found in images folder."
        )

    print("=" * 60)
    print("MULTIPLE IMAGE MODEL EVALUATION")
    print("=" * 60)

    print("Loading pretrained ViT...")

    model, class_names = load_model(device)

    experiments = [
        ("gradcam", -1, "Grad-CAM Block 12"),
        ("gradcam", -2, "Grad-CAM Block 11"),
        ("gradxact", -1, "Gradient x Activation Block 12"),
        ("gradxact", -2, "Gradient x Activation Block 11")
    ]

    all_results = []

    for image_path in image_paths:

        print("\n" + "=" * 60)
        print("Evaluating:", image_path.name)
        print("=" * 60)

        original_image, input_tensor = (
            preprocess_image(image_path, device)
        )

        class_index, class_name, confidence = (
            predict(
                model,
                input_tensor,
                class_names
            )
        )

        print("Prediction:", class_name)
        print(f"Confidence: {confidence:.2f}%")

        for method, layer, method_name in experiments:

            print("\nMethod:", method_name)

            experiment_dir = (
                output_root
                / image_path.name
                / f"{method}_layer_{abs(layer)}"
            )

            cam_engine = ViTGradCAM(
                model,
                layer_index=layer
            )

            try:

                heatmap, _ = cam_engine.generate(
                    input_tensor,
                    class_index,
                    method=method
                )

            finally:

                cam_engine.close()

            generate_visualization(
                original_image,
                heatmap,
                class_name,
                confidence,
                output_dir=experiment_dir,
                method_name=method_name
            )

            result = validate_heatmap(
                model=model,
                input_tensor=input_tensor,
                heatmap=heatmap,
                class_index=class_index,
                class_name=class_name,
                mask_ratio=0.20,
                random_trials=5,
                output_dir=experiment_dir
            )

            all_results.append({
                "image": image_path.name,
                "predicted_class": class_name,
                "confidence": confidence,
                "method": method,
                "layer": layer,
                "method_name": method_name,
                "high_drop": result[
                    "high_relevance_masking"
                ]["logit_drop"],
                "low_drop": result[
                    "low_relevance_masking"
                ]["logit_drop"],
                "random_drop": result[
                    "random_masking"
                ]["logit_drop"],
                "supported": result[
                    "faithfulness_supported"
                ]
            })

    summary = []

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    for method, layer, method_name in experiments:

        selected = [
            result for result in all_results
            if result["method"] == method
            and result["layer"] == layer
        ]

        supported_count = sum(
            result["supported"]
            for result in selected
        )

        average_high = float(np.mean([
            result["high_drop"]
            for result in selected
        ]))

        average_low = float(np.mean([
            result["low_drop"]
            for result in selected
        ]))

        average_random = float(np.mean([
            result["random_drop"]
            for result in selected
        ]))

        support_rate = (
            supported_count / len(selected) * 100
        )

        method_summary = {
            "method": method_name,
            "images_tested": len(selected),
            "supported_count": supported_count,
            "support_rate": support_rate,
            "average_high_drop": average_high,
            "average_low_drop": average_low,
            "average_random_drop": average_random
        }

        summary.append(method_summary)

        print("\nMethod:", method_name)

        print(
            f"Images supported: "
            f"{supported_count}/{len(selected)}"
        )

        print(f"Support rate: {support_rate:.2f}%")
        print(f"Average high drop: {average_high:.4f}")
        print(f"Average low drop: {average_low:.4f}")
        print(f"Average random drop: {average_random:.4f}")

    report = {
        "total_images": len(image_paths),
        "total_experiments": len(all_results),
        "individual_results": all_results,
        "method_summary": summary
    }

    report_path = (
        output_root / "evaluation_summary.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nEvaluation completed successfully!")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
