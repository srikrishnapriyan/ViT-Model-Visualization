import torch

from gradcam import compute_patch_cam


def test_heatmap_shape():

    activations = torch.rand(1, 197, 768)
    gradients = torch.rand(1, 197, 768)

    cam = compute_patch_cam(
        activations,
        gradients
    )

    assert cam.shape == (1, 14, 14)


def test_normalization():

    activations = torch.rand(1, 197, 768)
    gradients = torch.rand(1, 197, 768)

    cam = compute_patch_cam(
        activations,
        gradients
    )

    assert cam.min().item() >= 0
    assert cam.max().item() <= 1
    assert torch.isfinite(cam).all()


def test_zero_gradients():

    activations = torch.rand(1, 197, 768)
    gradients = torch.zeros(1, 197, 768)

    cam = compute_patch_cam(
        activations,
        gradients
    )

    assert torch.all(cam == 0)


def test_known_important_patch():

    activations = torch.zeros(1, 197, 768)
    gradients = torch.ones(1, 197, 768)

    # Make spatial patch 45 highly relevant
    activations[0, 46, 0] = 100

    cam = compute_patch_cam(
        activations,
        gradients
    )

    assert cam.flatten().argmax().item() == 45


def test_cls_token_exclusion():

    activations = torch.zeros(1, 197, 768)
    gradients = torch.ones(1, 197, 768)

    # Give the CLS token a very high value
    activations[0, 0, :] = 10000

    cam = compute_patch_cam(
        activations,
        gradients
    )

    # CLS token must not affect spatial heatmap
    assert torch.all(cam == 0)
def test_gradxact_shape():

    activations = torch.rand(1, 197, 768)
    gradients = torch.rand(1, 197, 768)

    cam = compute_patch_cam(
        activations,
        gradients,
        method="gradxact"
    )

    assert cam.shape == (1, 14, 14)


def test_gradxact_normalization():

    activations = torch.rand(1, 197, 768)
    gradients = torch.rand(1, 197, 768)

    cam = compute_patch_cam(
        activations,
        gradients,
        method="gradxact"
    )

    assert cam.min().item() >= 0
    assert cam.max().item() <= 1
    assert torch.isfinite(cam).all()


def test_gradxact_zero_gradients():

    activations = torch.rand(1, 197, 768)
    gradients = torch.zeros(1, 197, 768)

    cam = compute_patch_cam(
        activations,
        gradients,
        method="gradxact"
    )

    assert torch.all(cam == 0)


def test_gradxact_important_patch():

    activations = torch.zeros(1, 197, 768)
    gradients = torch.zeros(1, 197, 768)

    activations[0, 46, 0] = 10
    gradients[0, 46, 0] = 5

    cam = compute_patch_cam(
        activations,
        gradients,
        method="gradxact"
    )

    assert cam.flatten().argmax().item() == 45


def test_gradxact_cls_exclusion():

    activations = torch.zeros(1, 197, 768)
    gradients = torch.ones(1, 197, 768)

    activations[0, 0, :] = 10000

    cam = compute_patch_cam(
        activations,
        gradients,
        method="gradxact"
    )

    assert torch.all(cam == 0)
