import torch


def normalize_cam(cam):

    cam = torch.relu(cam)
    cam = cam.reshape(-1, 14, 14)

    cam_min = cam.amin(
        dim=(1, 2), keepdim=True
    )

    cam_max = cam.amax(
        dim=(1, 2), keepdim=True
    )

    return (cam - cam_min) / (
        cam_max - cam_min
    ).clamp_min(1e-8)


def compute_patch_cam(
    activations,
    gradients,
    method="gradcam"
):
    """Compute class-specific patch relevance."""

    if activations.shape != gradients.shape:
        raise ValueError(
            "Activation and gradient shapes differ."
        )

    # Remove CLS token
    activations = activations[:, 1:, :]
    gradients = gradients[:, 1:, :]

    if activations.shape[1] != 196:
        raise ValueError(
            "Expected 196 spatial patches."
        )

    if method == "gradcam":

        # Standard Grad-CAM
        weights = gradients.mean(
            dim=1, keepdim=True
        )

        cam = (
            activations * weights
        ).sum(dim=-1)

    elif method == "gradxact":

        # Patch-wise Gradient x Activation
        cam = (
            activations * gradients
        ).sum(dim=-1)

    else:
        raise ValueError(
            f"Unknown method: {method}"
        )

    return normalize_cam(cam)


class ViTGradCAM:

    def __init__(
        self,
        model,
        layer_index=-1
    ):

        self.model = model
        self.activations = None

        self.target_layer = (
            model.encoder.layers[layer_index].ln_1
        )

        self.hook = (
            self.target_layer.register_forward_hook(
                self.save_activations
            )
        )

    def save_activations(
        self, module, inputs, output
    ):
        self.activations = output

    @torch.enable_grad()
    def generate(
        self,
        input_tensor,
        class_index=None,
        method="gradcam"
    ):

        self.model.eval()
        self.activations = None

        input_tensor = (
            input_tensor.detach()
            .requires_grad_(True)
        )

        logits = self.model(input_tensor)

        if class_index is None:
            class_index = logits.argmax(
                dim=1
            ).item()

        class_score = logits[0, class_index]

        if self.activations is None:
            raise RuntimeError(
                "Activations were not captured."
            )

        gradients = torch.autograd.grad(
            outputs=class_score,
            inputs=self.activations
        )[0]

        print("Method:", method)

        print(
            "Activation shape:",
            self.activations.shape
        )

        print(
            "Gradient shape:",
            gradients.shape
        )

        cam = compute_patch_cam(
            self.activations.detach(),
            gradients.detach(),
            method=method
        )

        heatmap = cam[0].cpu().numpy()

        self.activations = None

        return heatmap, class_index

    def close(self):

        self.hook.remove()
        self.activations = None
