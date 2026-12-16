import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torchvision import transforms
from PIL import Image


def load_model(device):
    """Load a pretrained Vision Transformer."""

    weights = ViT_B_16_Weights.IMAGENET1K_V1

    model = vit_b_16(weights=weights)
    model = model.to(device)
    model.eval()

    class_names = weights.meta["categories"]

    return model, class_names


def preprocess_image(image_path, device):
    """Prepare an image for ViT classification."""

    original_image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    input_tensor = transform(original_image)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor = input_tensor.to(device)

    return original_image, input_tensor


def predict(model, input_tensor, class_names):
    """Return predicted class and confidence."""

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)

        confidence, class_index = torch.max(
            probabilities, dim=1
        )

    return (
        class_index.item(),
        class_names[class_index.item()],
        confidence.item() * 100
    )
