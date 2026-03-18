"""
Grad-CAM visualization for PlantDA-Lite models.

Usage:
    python src/visualize.py --checkpoint checkpoints/full_model_best.pth \
                            --dataset plantdoc \
                            --output results/figures/gradcam/ \
                            --num_images 20
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))

from models import get_model
from config import MEAN, STD, IMAGE_SIZE, NUM_CLASSES
from evaluate import PLANTDOC_TO_PLANTVILLAGE, load_checkpoint


# =============================================================================
# Grad-CAM
# =============================================================================

class GradCAM:
    """
    Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
    Seldin et al., ICCV 2017.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Class index to visualize. If None, uses predicted class.

        Returns:
            Heatmap as numpy array (H, W), values in [0, 1]
        """
        self.model.eval()
        input_tensor.requires_grad_(True)

        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0
        output.backward(gradient=one_hot)

        # Global average pool gradients over spatial dims
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weighted sum of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        return cam


def get_target_layer(model, model_name: str) -> torch.nn.Module:
    """Return the last convolutional layer for each model architecture."""
    if model_name == 'mobilenetv3_small':
        return model.backbone.features[-1]
    elif model_name == 'shufflenetv2':
        return model.backbone.conv5
    elif model_name == 'ghostnet':
        return model.conv_head
    else:
        raise ValueError(f"Unknown model for Grad-CAM: {model_name}")


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image.

    Args:
        image: Original image as numpy array (H, W, 3), uint8
        heatmap: Grad-CAM heatmap (H, W), values in [0, 1]
        alpha: Heatmap opacity

    Returns:
        Blended image as numpy array (H, W, 3), uint8
    """
    # Resize heatmap to image size
    h, w = image.shape[:2]
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0

    # Apply colormap (jet: blue=low, red=high)
    colormap = plt.cm.jet(heatmap_resized)[:, :, :3]  # (H, W, 3), float [0,1]
    colormap = (colormap * 255).astype(np.uint8)

    # Blend
    blended = (alpha * colormap + (1 - alpha) * image).astype(np.uint8)
    return blended


def visualize_gradcam(
    checkpoint_path: str,
    dataset: str = 'plantdoc',
    output_dir: str = 'results/figures/gradcam',
    num_images: int = 20,
    device: str = None,
):
    """
    Generate and save Grad-CAM visualizations.

    Args:
        checkpoint_path: Path to model checkpoint
        dataset: Dataset to visualize ('plantdoc' or 'plantvillage')
        output_dir: Directory to save output images
        num_images: Number of images to visualize
        device: Device string ('cuda' or 'cpu')
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load checkpoint and model
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint['config']
    model_name = config['model_name']

    model = get_model(
        model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        use_simam=config.get('use_simam', False),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Set up Grad-CAM
    target_layer = get_target_layer(model, model_name)
    gradcam = GradCAM(model, target_layer)

    # Load dataset
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    if dataset == 'plantdoc':
        from config import PLANTDOC_DIR
        from torchvision.datasets import ImageFolder
        ds = ImageFolder(str(PLANTDOC_DIR / 'test'), transform=val_transform)
        class_mapping = PLANTDOC_TO_PLANTVILLAGE
    else:
        from config import PLANTVILLAGE_DIR
        from torchvision.datasets import ImageFolder
        ds = ImageFolder(str(PLANTVILLAGE_DIR), transform=val_transform)
        class_mapping = None

    # Denormalize for display
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    indices = np.random.choice(len(ds), min(num_images, len(ds)), replace=False)

    print(f"Generating Grad-CAM for {len(indices)} images...")
    saved = 0

    for idx in indices:
        img_tensor, true_label = ds[idx]
        input_tensor = img_tensor.unsqueeze(0).to(device)

        # Get mapped target class for Grad-CAM
        if class_mapping and true_label in class_mapping:
            target_class = class_mapping[true_label]
        else:
            target_class = None  # use predicted

        # Generate heatmap
        heatmap = gradcam.generate(input_tensor.clone(), target_class)

        # Decode original image for display
        orig_img = img_tensor * std + mean
        orig_img = orig_img.permute(1, 2, 0).numpy()
        orig_img = np.clip(orig_img * 255, 0, 255).astype(np.uint8)
        orig_img_resized = np.array(Image.fromarray(orig_img).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        ))

        # Overlay
        overlay = overlay_heatmap(orig_img_resized, heatmap)

        # Get class name
        class_name = ds.classes[true_label]

        # Save side-by-side figure
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(orig_img_resized)
        axes[0].set_title(f"Original\n{class_name}", fontsize=9)
        axes[0].axis('off')

        axes[1].imshow(overlay)
        axes[1].set_title("Grad-CAM", fontsize=9)
        axes[1].axis('off')

        plt.tight_layout()
        out_file = output_path / f"gradcam_{saved:03d}_{class_name.replace(' ', '_')}.png"
        plt.savefig(str(out_file), dpi=100, bbox_inches='tight')
        plt.close()

        saved += 1

    print(f"Saved {saved} Grad-CAM images to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualizations")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='plantdoc', choices=['plantdoc', 'plantvillage'])
    parser.add_argument('--output', type=str, default='results/figures/gradcam', help='Output directory')
    parser.add_argument('--num_images', type=int, default=20, help='Number of images to visualize')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    args = parser.parse_args()

    visualize_gradcam(
        checkpoint_path=args.checkpoint,
        dataset=args.dataset,
        output_dir=args.output,
        num_images=args.num_images,
        device=args.device,
    )


if __name__ == '__main__':
    main()
