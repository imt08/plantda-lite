"""
Background segmentation for PlantVillage images.

Uses DeepLabV3-ResNet50 (pretrained on COCO) to generate foreground masks
for all PlantVillage images. Masks are saved as uint8 PNGs (255=foreground, 0=background).

Runtime: ~6-8 hrs for 169K images on A100.

Usage:
    python src/segment_backgrounds.py
    python src/segment_backgrounds.py --input data/plantvillage --output data/plantvillage_masks
    python src/segment_backgrounds.py --batch_size 32 --workers 8
"""

import os
import sys
import argparse
import time
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

try:
    from config import PLANTVILLAGE_DIR, DATA_DIR
except ImportError:
    from .config import PLANTVILLAGE_DIR, DATA_DIR

# COCO class indices that correspond to plants/leaves
# 17 = potted plant, but for leaf segmentation we use a GrabCut fallback
# DeepLabV3 on COCO doesn't have a "leaf" class — we use it to detect
# non-background (anything not sky/ground) + GrabCut refinement
COCO_BACKGROUND_CLASSES = {0}  # 0 = background in DeepLabV3 COCO


def get_model(device: torch.device) -> torch.nn.Module:
    """Load pretrained DeepLabV3-ResNet50."""
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    model = deeplabv3_resnet50(weights=weights)
    model.eval()
    model.to(device)
    return model


def get_transform():
    """Preprocessing transform for DeepLabV3."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def grabcut_mask(image_np: np.ndarray, init_mask: np.ndarray) -> np.ndarray:
    """
    Refine mask using GrabCut initialized from DeepLabV3 output.

    Args:
        image_np: RGB image as numpy array (H, W, 3)
        init_mask: Binary mask from DeepLabV3 (H, W), 1=foreground

    Returns:
        Refined binary mask (H, W), 1=foreground
    """
    import cv2

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # Convert init_mask to GrabCut format
    gc_mask = np.where(init_mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)

    # Add a border as definite background
    border = 5
    gc_mask[:border, :] = cv2.GC_BGD
    gc_mask[-border:, :] = cv2.GC_BGD
    gc_mask[:, :border] = cv2.GC_BGD
    gc_mask[:, -border:] = cv2.GC_BGD

    img_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    try:
        cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    except Exception:
        refined = init_mask.astype(np.uint8)

    return refined


def deeplab_mask(model: torch.nn.Module, image_pil: Image.Image,
                 transform, device: torch.device) -> np.ndarray:
    """
    Generate foreground mask using DeepLabV3.

    Strategy: anything that's NOT background class (0) is foreground.
    For plant images this works well since the leaf is the main subject.

    Args:
        model: DeepLabV3 model
        image_pil: PIL image (RGB)
        transform: Preprocessing transform
        device: torch device

    Returns:
        Binary mask (H, W), 1=foreground
    """
    orig_w, orig_h = image_pil.size
    img_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)['out']  # (1, num_classes, H, W)

    pred = output.argmax(dim=1).squeeze(0).cpu().numpy()  # (H, W)

    # Foreground = not background
    mask = (pred != 0).astype(np.uint8)

    # Resize back to original size if needed
    if mask.shape != (orig_h, orig_w):
        mask_pil = Image.fromarray(mask * 255)
        mask_pil = mask_pil.resize((orig_w, orig_h), Image.NEAREST)
        mask = (np.array(mask_pil) > 127).astype(np.uint8)

    return mask


def color_threshold_mask(image_np: np.ndarray) -> np.ndarray:
    """
    Simple HSV-based green/plant color thresholding as fallback.

    Args:
        image_np: RGB image (H, W, 3)

    Returns:
        Binary mask (H, W), 1=foreground
    """
    import cv2

    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)

    # Green range in HSV
    lower_green = np.array([25, 30, 30])
    upper_green = np.array([100, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Yellow-brown range (diseased leaves)
    lower_yellow = np.array([10, 30, 30])
    upper_yellow = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    combined = cv2.bitwise_or(green_mask, yellow_mask)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    return (combined > 0).astype(np.uint8)


def process_image(args):
    """Process a single image — used for multiprocessing."""
    img_path, mask_path, use_grabcut = args

    try:
        image_pil = Image.open(img_path).convert('RGB')
        image_np = np.array(image_pil)

        # Fallback: color threshold (no GPU needed per-process)
        mask = color_threshold_mask(image_np)

        if use_grabcut:
            mask = grabcut_mask(image_np, mask)

        # Save mask as uint8 PNG (255=foreground, 0=background)
        mask_img = Image.fromarray((mask * 255).astype(np.uint8))
        os.makedirs(os.path.dirname(mask_path), exist_ok=True)
        mask_img.save(mask_path)
        return True, img_path

    except Exception as e:
        return False, f"{img_path}: {e}"


def find_all_images(input_dir: Path):
    """Find all image files recursively."""
    extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    images = []
    for ext in extensions:
        images.extend(input_dir.rglob(f'*{ext}'))
    return sorted(images)


def segment_with_deeplab(input_dir: Path, output_dir: Path,
                          batch_size: int, device: torch.device,
                          use_grabcut: bool, resume: bool):
    """Main segmentation loop using DeepLabV3 on GPU."""

    print(f"Loading DeepLabV3-ResNet50...")
    model = get_model(device)
    transform = get_transform()
    print(f"Model loaded on {device}")

    all_images = find_all_images(input_dir)
    print(f"Found {len(all_images):,} images in {input_dir}")

    # Build list of (img_path, mask_path) pairs
    tasks = []
    skipped = 0
    for img_path in all_images:
        rel_path = img_path.relative_to(input_dir)
        mask_path = output_dir / rel_path.with_suffix('.png')

        if resume and mask_path.exists():
            skipped += 1
            continue
        tasks.append((img_path, mask_path))

    if skipped > 0:
        print(f"Resuming: skipping {skipped:,} already-processed images")
    print(f"To process: {len(tasks):,} images")

    if len(tasks) == 0:
        print("All images already processed!")
        return

    # Process in batches
    start_time = time.time()
    success = 0
    failed = 0

    for i in range(0, len(tasks), batch_size):
        batch_tasks = tasks[i:i + batch_size]
        batch_images = []
        batch_paths = []

        # Load batch
        for img_path, mask_path in batch_tasks:
            try:
                img = Image.open(img_path).convert('RGB')
                batch_images.append((img, img_path, mask_path))
                batch_paths.append(mask_path)
            except Exception as e:
                failed += 1
                print(f"  Failed to load {img_path}: {e}")

        if not batch_images:
            continue

        # Run DeepLabV3 on batch
        tensors = torch.stack([transform(img) for img, _, _ in batch_images]).to(device)

        with torch.no_grad():
            outputs = model(tensors)['out']  # (B, num_classes, H, W)

        preds = outputs.argmax(dim=1).cpu().numpy()  # (B, H, W)

        # Save masks
        for j, (img_pil, img_path, mask_path) in enumerate(batch_images):
            try:
                orig_w, orig_h = img_pil.size
                mask = (preds[j] != 0).astype(np.uint8)

                # Resize if needed
                if mask.shape != (orig_h, orig_w):
                    mask_pil_tmp = Image.fromarray(mask * 255)
                    mask_pil_tmp = mask_pil_tmp.resize((orig_w, orig_h), Image.NEAREST)
                    mask = (np.array(mask_pil_tmp) > 127).astype(np.uint8)

                # Optional GrabCut refinement
                if use_grabcut:
                    img_np = np.array(img_pil)
                    mask = grabcut_mask(img_np, mask)

                # Save
                os.makedirs(mask_path.parent, exist_ok=True)
                mask_img = Image.fromarray((mask * 255).astype(np.uint8))
                mask_img.save(mask_path)
                success += 1

            except Exception as e:
                failed += 1
                print(f"  Failed to save mask for {img_path}: {e}")

        # Progress update every 100 batches
        processed = i + len(batch_tasks)
        if (i // batch_size) % 100 == 0 or processed >= len(tasks):
            elapsed = time.time() - start_time
            rate = processed / elapsed if elapsed > 0 else 0
            eta = (len(tasks) - processed) / rate if rate > 0 else 0
            print(f"  [{processed:>6,}/{len(tasks):,}] "
                  f"{rate:.1f} img/s | "
                  f"ETA: {eta/60:.1f} min | "
                  f"Success: {success} | Failed: {failed}")

    elapsed = time.time() - start_time
    print(f"\nDone! {success:,} masks saved in {elapsed/60:.1f} min")
    print(f"Failed: {failed}")
    print(f"Output: {output_dir}")


def verify_masks(input_dir: Path, output_dir: Path):
    """Quick verification: count masks vs images and show sample stats."""
    all_images = find_all_images(input_dir)
    all_masks = list(output_dir.rglob('*.png'))

    print(f"\nVerification:")
    print(f"  Images:  {len(all_images):,}")
    print(f"  Masks:   {len(all_masks):,}")
    print(f"  Missing: {len(all_images) - len(all_masks):,}")

    # Sample a few masks and check foreground ratio
    if all_masks:
        import random
        sample = random.sample(all_masks, min(10, len(all_masks)))
        ratios = []
        for m in sample:
            arr = np.array(Image.open(m))
            ratios.append((arr > 127).mean())
        print(f"  Avg foreground ratio (sample): {np.mean(ratios):.2%}")


def main():
    parser = argparse.ArgumentParser(description="Generate background segmentation masks for PlantVillage")
    parser.add_argument('--input', type=str, default=str(PLANTVILLAGE_DIR),
                        help='Input image directory (default: data/plantvillage)')
    parser.add_argument('--output', type=str, default=str(DATA_DIR / 'plantvillage_masks'),
                        help='Output mask directory (default: data/plantvillage_masks)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for GPU inference (default: 64)')
    parser.add_argument('--grabcut', action='store_true',
                        help='Apply GrabCut refinement (slower but better masks)')
    parser.add_argument('--resume', action='store_true', default=True,
                        help='Skip already-processed images (default: True)')
    parser.add_argument('--no_resume', action='store_true',
                        help='Reprocess all images from scratch')
    parser.add_argument('--verify', action='store_true',
                        help='Only verify existing masks, do not process')
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    resume = args.resume and not args.no_resume

    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    if args.verify:
        verify_masks(input_dir, output_dir)
        return

    print(f"\nInput:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Batch:  {args.batch_size}")
    print(f"GrabCut refinement: {args.grabcut}")
    print(f"Resume: {resume}")
    print()

    segment_with_deeplab(
        input_dir=input_dir,
        output_dir=output_dir,
        batch_size=args.batch_size,
        device=device,
        use_grabcut=args.grabcut,
        resume=resume,
    )

    verify_masks(input_dir, output_dir)


if __name__ == '__main__':
    main()
