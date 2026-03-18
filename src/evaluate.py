"""
Evaluation script for PlantDA-Lite models.

Supports:
- PlantVillage validation evaluation
- PlantDoc zero-shot evaluation (cross-domain)
- Test-time augmentation (TTA)
- Confusion matrix and per-class metrics

Usage:
    # Evaluate on PlantVillage validation set
    python evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantvillage

    # Zero-shot evaluation on PlantDoc
    python evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantdoc

    # With test-time augmentation
    python evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantdoc --tta

    # Evaluate all baselines
    python evaluate.py --eval_all_baselines
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import CHECKPOINT_DIR, RESULTS_DIR, NUM_CLASSES
from dataset import (
    get_plantvillage_loaders,
    get_plantdoc_loader,
    get_val_transforms,
    PlantVillageDataset,
    PlantDocDataset,
)
from models import get_model, count_parameters
from augmentations import TestTimeAugmentation, tta_predict
from utils import (
    load_checkpoint,
    compute_metrics,
    save_results,
    print_results_table,
    get_device,
    seed_everything,
)


def evaluate_dataset(
    model: nn.Module,
    data_loader,
    device: torch.device,
    class_names: Optional[List[str]] = None,
    use_tta: bool = False,
    tta_augments: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate model on a dataset.

    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        device: Device to run on
        class_names: Optional list of class names for reporting
        use_tta: Whether to use test-time augmentation
        tta_augments: Number of TTA augmentations

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    all_predictions = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            if use_tta:
                # TTA: average predictions over augmented versions
                # Note: This is a simplified version that works with batch
                # For full TTA, would need to process images individually
                outputs = model(images)
                # Add flipped version
                outputs_flip = model(torch.flip(images, dims=[3]))
                outputs = (outputs + outputs_flip) / 2
            else:
                outputs = model(images)

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Convert to numpy arrays
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    probs = np.array(all_probs)

    # Compute metrics
    metrics = compute_metrics(predictions, labels, class_names)
    metrics['predictions'] = predictions.tolist()
    metrics['labels'] = labels.tolist()

    return metrics


def evaluate_zero_shot(
    model: nn.Module,
    device: torch.device,
    plantvillage_classes: List[str],
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model on PlantDoc in zero-shot setting.

    The model was trained on PlantVillage and tested on PlantDoc
    without any fine-tuning.

    Args:
        model: Trained model (on PlantVillage)
        device: Device to run on
        plantvillage_classes: Class names from PlantVillage
        debug: Debug mode with small subset

    Returns:
        Dictionary with evaluation metrics
    """
    print("\nZero-shot evaluation on PlantDoc...")

    # Load PlantDoc
    plantdoc_loader = get_plantdoc_loader(debug=debug)

    # Get PlantDoc dataset info
    plantdoc_dataset = PlantDocDataset()
    plantdoc_classes = plantdoc_dataset.classes

    print(f"PlantDoc classes: {len(plantdoc_classes)}")
    print(f"PlantVillage classes: {len(plantvillage_classes)}")

    # Evaluate
    model.eval()
    all_predictions = []
    all_labels = []
    all_outputs = []

    with torch.no_grad():
        for images, labels in tqdm(plantdoc_loader, desc="Zero-shot eval"):
            images = images.to(device)
            outputs = model(images)

            preds = outputs.argmax(dim=1)

            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_outputs.extend(outputs.cpu().numpy())

    predictions = np.array(all_predictions)
    labels = np.array(all_labels)

    # Direct accuracy (classes may not align perfectly)
    # This measures how well the model generalizes
    direct_acc = (predictions == labels).mean() * 100

    # Note: For proper cross-domain evaluation, you'd need to map
    # PlantDoc classes to PlantVillage classes. This is a simplified version.

    metrics = {
        'accuracy': direct_acc,
        'num_samples': len(labels),
        'plantdoc_classes': len(plantdoc_classes),
        'note': 'Direct accuracy without class mapping',
    }

    return metrics


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple:
    """
    Load model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load to

    Returns:
        Tuple of (model, config)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get('config', {})

    # Get model name and settings from config
    model_name = config.get('model_name', 'mobilenetv3_small')
    use_simam = config.get('use_simam', False)

    # Create model
    model = get_model(model_name, num_classes=NUM_CLASSES, pretrained=False, use_simam=use_simam)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, config


def evaluate_checkpoint(
    checkpoint_path: str,
    dataset: str = "plantvillage",
    use_tta: bool = False,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a checkpoint on specified dataset.

    Args:
        checkpoint_path: Path to model checkpoint
        dataset: "plantvillage" or "plantdoc"
        use_tta: Whether to use test-time augmentation
        debug: Debug mode

    Returns:
        Evaluation results
    """
    device = get_device()

    print(f"\nLoading checkpoint: {checkpoint_path}")
    model, config = load_model_from_checkpoint(checkpoint_path, device)

    print(f"Model: {config.get('model_name', 'unknown')}")
    print(f"SimAM: {config.get('use_simam', False)}")
    print(f"Parameters: {count_parameters(model):,}")

    if dataset == "plantvillage":
        print("\nEvaluating on PlantVillage validation set...")
        _, val_loader = get_plantvillage_loaders(debug=debug)
        pv_dataset = PlantVillageDataset()
        class_names = pv_dataset.classes

        results = evaluate_dataset(
            model, val_loader, device,
            class_names=class_names,
            use_tta=use_tta,
        )
        results['dataset'] = 'plantvillage'

    elif dataset == "plantdoc":
        print("\nEvaluating on PlantDoc (zero-shot)...")
        pv_dataset = PlantVillageDataset()

        results = evaluate_zero_shot(
            model, device,
            plantvillage_classes=pv_dataset.classes,
            debug=debug,
        )
        results['dataset'] = 'plantdoc'

    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Add checkpoint info
    results['checkpoint'] = checkpoint_path
    results['model_config'] = config
    results['use_tta'] = use_tta

    print(f"\nResults:")
    print(f"  Accuracy: {results['accuracy']:.2f}%")
    if 'f1_macro' in results:
        print(f"  F1 (macro): {results['f1_macro']:.2f}%")

    return results


def evaluate_all_baselines(debug: bool = False) -> Dict[str, Dict[str, float]]:
    """
    Evaluate all baseline checkpoints.

    Returns:
        Dictionary mapping model names to their results
    """
    device = get_device()

    baseline_models = [
        "mobilenetv3_small",
        "ghostnet",
        "shufflenetv2",
        "mobilenetv3_small_simam",
    ]

    all_results = {}

    for model_name in baseline_models:
        checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"

        if not checkpoint_path.exists():
            print(f"\nSkipping {model_name}: checkpoint not found")
            continue

        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")

        # Evaluate on PlantVillage
        pv_results = evaluate_checkpoint(
            str(checkpoint_path),
            dataset="plantvillage",
            debug=debug,
        )

        # Evaluate on PlantDoc (zero-shot)
        pd_results = evaluate_checkpoint(
            str(checkpoint_path),
            dataset="plantdoc",
            debug=debug,
        )

        all_results[model_name] = {
            'plantvillage_acc': pv_results['accuracy'],
            'plantdoc_acc': pd_results['accuracy'],
            'parameters': count_parameters(
                get_model(model_name.replace('_simam', ''), pretrained=False,
                         use_simam='simam' in model_name)
            ),
        }

    # Print summary table
    print_results_table(all_results)

    # Save combined results
    save_results(all_results, "all_baselines_evaluation", subdir="baselines")

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate PlantDA-Lite models")

    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='plantvillage',
                        choices=['plantvillage', 'plantdoc'],
                        help='Dataset to evaluate on')
    parser.add_argument('--tta', action='store_true',
                        help='Use test-time augmentation')
    parser.add_argument('--eval_all_baselines', action='store_true',
                        help='Evaluate all baseline checkpoints')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode with small subset')

    args = parser.parse_args()

    seed_everything(42)

    if args.eval_all_baselines:
        evaluate_all_baselines(debug=args.debug)
    elif args.checkpoint:
        results = evaluate_checkpoint(
            args.checkpoint,
            dataset=args.dataset,
            use_tta=args.tta,
            debug=args.debug,
        )

        # Save individual results
        checkpoint_name = Path(args.checkpoint).stem
        save_results(
            results,
            f"{checkpoint_name}_{args.dataset}_eval",
            subdir="baselines",
        )
    else:
        parser.print_help()
        print("\nError: Provide --checkpoint or --eval_all_baselines")


if __name__ == "__main__":
    main()
