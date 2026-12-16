import json
from pathlib import Path

import torch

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

    image_path = "images/input.jpg"

    print("Loading pretrained ViT...")

    model, class_names = load_model(device)

    original_image, input_tensor = preprocess_image(
        image_path,
        device
    )

    class_index, class_name, confidence = predict(
        model,
        input_tensor,
        class_names
    )

    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence:.2f}%")

    experiments = [
        ("gradcam", -1),
        ("gradxact", -1),
        ("gradcam", -2),
        ("gradxact", -2)
    ]

    summary = []

    for method, layer in experiments:

        experiment_name = (
            f"{method}_layer_{abs(layer)}"
        )

        output_dir = (
            Path("comparison") / experiment_name
        )

        print("\n" + "=" * 55)
        print("Experiment:", experiment_name)
        print("=" * 55)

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
            output_dir=output_dir
        )

        results = validate_heatmap(
            model=model,
            input_tensor=input_tensor,
            heatmap=heatmap,
            class_index=class_index,
            class_name=class_name,
            output_dir=output_dir
        )

        high = results[
            "high_relevance_masking"
        ]["logit_drop"]

        low = results[
            "low_relevance_masking"
        ]["logit_drop"]

        random = results[
            "random_masking"
        ]["logit_drop"]

        summary.append({
            "experiment": experiment_name,
            "method": method,
            "layer": layer,
            "high_drop": high,
            "low_drop": low,
            "random_drop": random,
            "faithfulness_supported": results[
                "faithfulness_supported"
            ]
        })

    print("\n" + "=" * 55)
    print("FINAL METHOD COMPARISON")
    print("=" * 55)

    for result in summary:

        print("\nExperiment:", result["experiment"])

        print(
            f"High drop: "
            f"{result['high_drop']:.4f}"
        )

        print(
            f"Low drop: "
            f"{result['low_drop']:.4f}"
        )

        print(
            f"Random drop: "
            f"{result['random_drop']:.4f}"
        )

        print(
            "Faithfulness supported:",
            result["faithfulness_supported"]
        )

    with open(
        "comparison/summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\nComparison completed successfully!")


if __name__ == "__main__":
    main()
