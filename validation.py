import json
from pathlib import Path

import numpy as np
import torch


def mask_patches(input_tensor, patch_indices, patch_size=16):
    """Replace selected patches with normalized mean pixels."""

    masked_image = input_tensor.detach().clone()

    grid_width = input_tensor.shape[-1] // patch_size

    for index in patch_indices:

        row = int(index) // grid_width
        col = int(index) % grid_width

        y1 = row * patch_size
        y2 = y1 + patch_size

        x1 = col * patch_size
        x2 = x1 + patch_size

        masked_image[:, :, y1:y2, x1:x2] = 0.0

    return masked_image


@torch.no_grad()
def get_class_score(model, input_tensor, class_index):
    """Return target class logit and probability."""

    logits = model(input_tensor)

    probabilities = torch.softmax(logits, dim=1)

    return {
        "logit": float(logits[0, class_index].item()),
        "confidence": float(
            probabilities[0, class_index].item() * 100
        )
    }


def validate_heatmap(
    model,
    input_tensor,
    heatmap,
    class_index,
    class_name,
    mask_ratio=0.20,
    random_trials=5,
    output_dir="outputs"
):
    """Evaluate Grad-CAM using patch perturbation."""

    model.eval()

    if heatmap.shape != (14, 14):
        raise ValueError("Expected a 14 x 14 heatmap.")

    if not np.isfinite(heatmap).all():
        raise ValueError("Heatmap contains invalid values.")

    if not 0 < mask_ratio < 1:
        raise ValueError("Invalid masking ratio.")

    flat_heatmap = heatmap.flatten()

    total_patches = len(flat_heatmap)

    num_masked = max(
        1, int(total_patches * mask_ratio)
    )

    ranked_indices = np.argsort(
        flat_heatmap,
        kind="stable"
    )

    # Select most and least relevant patches
    high_indices = ranked_indices[-num_masked:]
    low_indices = ranked_indices[:num_masked]

    baseline = get_class_score(
        model, input_tensor, class_index
    )

    high_masked = mask_patches(
        input_tensor, high_indices
    )

    low_masked = mask_patches(
        input_tensor, low_indices
    )

    high_score = get_class_score(
        model, high_masked, class_index
    )

    low_score = get_class_score(
        model, low_masked, class_index
    )

    # Random masking baseline
    rng = np.random.default_rng(42)

    random_scores = []

    for _ in range(random_trials):

        random_indices = rng.choice(
            total_patches,
            size=num_masked,
            replace=False
        )

        random_masked = mask_patches(
            input_tensor,
            random_indices
        )

        score = get_class_score(
            model,
            random_masked,
            class_index
        )

        random_scores.append(score)

    random_logit = float(np.mean([
        score["logit"]
        for score in random_scores
    ]))

    random_confidence = float(np.mean([
        score["confidence"]
        for score in random_scores
    ]))

    # Calculate target class score drops
    high_drop = baseline["logit"] - high_score["logit"]
    low_drop = baseline["logit"] - low_score["logit"]
    random_drop = baseline["logit"] - random_logit

    informative = bool(np.ptp(flat_heatmap) > 1e-8)

    supported = bool(
        informative
        and high_drop > 0
        and high_drop > low_drop
        and high_drop > random_drop
    )

    if supported:
        conclusion = (
            "Perturbation results support the heatmap: "
            "high-relevance masking caused the largest "
            "target class logit decrease."
        )
    else:
        conclusion = (
            "Perturbation results do not fully support "
            "the heatmap. Further analysis is required."
        )

    results = {
        "predicted_class": class_name,
        "class_index": class_index,
        "total_patches": total_patches,
        "masked_patches": num_masked,
        "actual_mask_percentage": (
            num_masked / total_patches * 100
        ),
        "random_seed": 42,
        "random_trials": random_trials,
        "baseline": baseline,
        "high_relevance_masking": {
            **high_score,
            "logit_drop": high_drop
        },
        "low_relevance_masking": {
            **low_score,
            "logit_drop": low_drop
        },
        "random_masking": {
            "logit": random_logit,
            "confidence": random_confidence,
            "logit_drop": random_drop,
            "individual_trials": random_scores
        },
        "informative_heatmap": informative,
        "faithfulness_supported": supported,
        "conclusion": conclusion
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "validation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\n--- Perturbation Validation ---")

    print(f"Target class: {class_name}")
    print(f"Total patches: {total_patches}")
    print(f"Masked patches: {num_masked}")

    print(
        f"Original confidence: "
        f"{baseline['confidence']:.2f}%"
    )

    print(
        f"High relevance masked: "
        f"{high_score['confidence']:.2f}%"
    )

    print(
        f"Low relevance masked: "
        f"{low_score['confidence']:.2f}%"
    )

    print(
        f"Random masking average: "
        f"{random_confidence:.2f}%"
    )

    print("\n--- Target Class Logit Drops ---")

    print(f"High relevance: {high_drop:.4f}")
    print(f"Low relevance: {low_drop:.4f}")
    print(f"Random average: {random_drop:.4f}")

    print(f"\nConclusion: {conclusion}")

    print(
        f"\nValidation report saved to "
        f"{output_dir / 'validation.json'}"
    )

    return results
