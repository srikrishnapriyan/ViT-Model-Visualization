# Vision Transformer Model Visualization

**Detect Technologies — Take-Home Assignment**

## Overview

This project implements class-specific image explanations for a pretrained Vision Transformer (ViT-B/16) using PyTorch. Grad-CAM and an alternative patch-wise Gradient × Activation method are implemented manually, without external model-interpretability libraries.

![Example visualization](outputs/visualization.png)

## Installation and execution

Open the project folder in VS Code. The reported experiments were run on Windows using Python 3.14.3 and CPU inference. Use a Python version supported by the selected PyTorch and torchvision releases.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The first run requires internet access to download pretrained weights if they are not already cached. No training is required. Place an input photograph at `images/input.jpg`, or specify another image using `--image`.

```powershell
python main.py --image images/cat.jpg --output outputs_cat
python main.py --method gradxact --output outputs_gradxact
python main.py --layer -1 --output outputs_last_block
python main.py --help
python -m pytest -v
python compare_methods.py
python evaluate_images.py
```

CPU is the default. Use `--device auto` to select CUDA when available. The multiple-image evaluation processes supported image files in `images/`.

## Approach and ViT adaptation

ViT-B/16 processes a 224 × 224 input as 196 spatial patches of size 16 × 16, plus a classification (CLS) token. The selected layer produces activations and gradients of shape `[1, 197, 768]`. A PyTorch forward hook captures the activations, and `torch.autograd.grad` computes gradients of the selected class logit with respect to those activations.

The CLS token is excluded from the spatial map. The remaining 196 tokens are arranged in their original 14 × 14 patch grid. For Grad-CAM, channel weights are computed by averaging the class gradients across patches:

- `alpha[k] = mean_p(G[p,k])`
- `CAM[p] = ReLU(sum_k(alpha[k] * A[p,k]))`

For Gradient × Activation, patch-specific gradients are retained:

- `CAM[p] = ReLU(sum_k(G[p,k] * A[p,k]))`

The resulting map is min-max normalized with a numerical safeguard, resized for display and overlaid on the input image. A constant map is not treated as an informative explanation. These maps represent positive class relevance estimates, not raw self-attention probabilities.

## Implementation decisions and assumptions

- Use the predicted class logit as the explanation target, rather than the softmax probability.
- Use evaluation mode and pretrained ImageNet classification weights.
- Default to the first layer normalization of transformer block 11 (`model.encoder.layers[-2].ln_1`). This is before self-attention, allowing spatial token gradients to contribute to the CLS-based prediction. The final block's corresponding layer is also evaluated.
- Keep the original Grad-CAM method and Gradient × Activation available for comparison.
- Assume a single image, a 224 × 224 model input and the ViT-B/16 token layout. Other architectures may require different grid sizes or target layers.
- Spatial alignment requires the displayed image and model input to share the same geometric preprocessing. Heatmap interpolation is for display and does not increase the underlying patch resolution.

## Validation

Ten automated tests passed, covering output shape, normalization, zero gradients, a synthetic known-important patch and CLS-token exclusion for both methods.

A perturbation experiment masks approximately 20% of input patches (39 of 196), comparing the highest-ranked patches, lowest-ranked patches and five random selections. The random seed in the reported baseline is 42. Logit drop is the original target-class logit minus its value after masking. A larger drop for high-relevance masking than for low-relevance and average random masking supports the explanation under this test.

### German shepherd example

Original predicted class: German shepherd (class index 235), confidence 90.97%.

| Method | Block | High logit drop | Low logit drop | Random drop | Supported |
|---|---:|---:|---:|---:|---|
| Grad-CAM | 12 | -0.0309 | 1.1584 | 0.4830 | No |
| Gradient × Activation | 12 | 1.0553 | -0.0459 | 0.4830 | Yes |
| Grad-CAM | 11 | 1.3137 | -0.0163 | 0.4830 | Yes |
| Gradient × Activation | 11 | 2.1932 | 0.6857 | 0.4830 | Yes |

For the default Grad-CAM configuration, high-relevance masking reduced target-class confidence to 58.58%. For Gradient × Activation at block 11, it reduced confidence to 39.48%.

### Four-image evaluation

| Method | Block | Mean high drop | Mean low drop | Mean random drop | Support |
|---|---:|---:|---:|---:|---:|
| Grad-CAM | 12 | 0.9510 | 0.4117 | 0.7153 | 3/4 |
| Grad-CAM | 11 | 1.7247 | 0.8823 | 0.7153 | 3/4 |
| Gradient × Activation | 12 | 1.3311 | 0.8787 | 0.7153 | 3/4 |
| Gradient × Activation | 11 | 1.5345 | 0.7178 | 0.7153 | 3/4 |

All four configurations achieved a 75% perturbation support rate. Block 11 Grad-CAM was selected as the default because it achieved the highest mean high-relevance logit drop on these images. Gradient × Activation at block 11 performed best on the German shepherd example alone. The selection is exploratory and was made using the same four images, not an independent test set.

## Project structure

```text
main.py                  Command-line application
model.py                 Model loading and image preprocessing
gradcam.py               Manual relevance algorithms
visualization.py         Heatmap and overlay generation
validation.py            Perturbation validation
compare_methods.py       Layer and method comparison
evaluate_images.py       Multiple-image evaluation
tests/test_gradcam.py    Unit tests
images/                  Input images
outputs/                 Default visualization and validation report
comparison/              Single-image comparison results
evaluation/              Multiple-image results
requirements.txt         Direct dependencies
requirements-lock.txt    Recorded environment dependencies
```

Generated outputs include `heatmap.png`, `overlay.png`, `visualization.png`, `patch_heatmap.npy` and, unless validation is skipped, `validation.json`. Aggregate results are stored in `comparison/summary.json` and `evaluation/evaluation_summary.json`.

## Limitations

The heatmap is a coarse 14 × 14 relevance estimate and is not an object segmentation mask or proof of causal reasoning. Masking can introduce out-of-distribution inputs, and patch interactions may affect the results. The small evaluation set and single masking ratio limit generalization. The 75% support rate is not classification accuracy. Unit tests verify numerical properties but cannot establish semantic correctness. CPU execution was verified; CUDA execution was not verified in the reported runs.

## References

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021. https://arxiv.org/abs/2010.11929
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017. https://arxiv.org/abs/1610.02391
- PyTorch and torchvision documentation: https://pytorch.org/docs/stable/ and https://docs.pytorch.org/vision/stable/
