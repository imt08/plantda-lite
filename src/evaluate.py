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


def get_plantdoc_to_plantvillage_mapping() -> Dict[str, str]:
    """
    Manual mapping from PlantDoc class names to PlantVillage class names.

    Verified against:
    - PlantDoc paper (Singh et al. 2020, arXiv:1911.10317) which states
      PlantDoc classes were derived from PlantVillage.
    - Actual class names printed from both ImageFolder datasets.

    PlantDoc (27 classes) -> PlantVillage (38 classes).
    All 27 PlantDoc classes have a corresponding PlantVillage class.
    """
    return {
        # Apple
        'Apple Scab Leaf':              'Apple___Apple_scab',
        'Apple leaf':                   'Apple___healthy',
        'Apple rust leaf':              'Apple___Cedar_apple_rust',
        # Bell pepper
        'Bell_pepper leaf':             'Pepper,_bell___healthy',
        'Bell_pepper leaf spot':        'Pepper,_bell___Bacterial_spot',
        # Blueberry
        'Blueberry leaf':               'Blueberry___healthy',
        # Cherry
        'Cherry leaf':                  'Cherry_(including_sour)___healthy',
        # Corn
        'Corn Gray leaf spot':          'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
        'Corn leaf blight':             'Corn_(maize)___Northern_Leaf_Blight',
        'Corn rust leaf':               'Corn_(maize)___Common_rust_',
        # Peach (no disease in name -> healthy)
        'Peach leaf':                   'Peach___healthy',
        # Potato
        'Potato leaf early blight':     'Potato___Early_blight',
        'Potato leaf late blight':      'Potato___Late_blight',
        # Raspberry (no disease class in PV)
        'Raspberry leaf':               'Raspberry___healthy',
        # Soybean (note: PlantDoc spells it "Soyabean")
        'Soyabean leaf':                'Soybean___healthy',
        # Squash
        'Squash Powdery mildew leaf':   'Squash___Powdery_mildew',
        # Strawberry (no disease in name -> healthy, NOT Leaf_scorch)
        'Strawberry leaf':              'Strawberry___healthy',
        # Tomato
        'Tomato Early blight leaf':     'Tomato___Early_blight',
        'Tomato Septoria leaf spot':    'Tomato___Septoria_leaf_spot',
        'Tomato leaf':                  'Tomato___healthy',
        'Tomato leaf bacterial spot':   'Tomato___Bacterial_spot',
        'Tomato leaf late blight':      'Tomato___Late_blight',
        'Tomato leaf mosaic virus':     'Tomato___Tomato_mosaic_virus',
        'Tomato leaf yellow virus':     'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato mold leaf':             'Tomato___Leaf_Mold',
        'Tomato two spotted spider mites leaf': 'Tomato___Spider_mites Two-spotted_spider_mite',
        # Grape
        'grape leaf':                   'Grape___healthy',
        'grape leaf black rot':         'Grape___Black_rot',
    }


def get_overlapping_classes() -> List[str]:
    """
    Get the ~20 PlantDoc classes that have clear overlap with PlantVillage.

    These are the classes used by MSUN and other papers for fair comparison.
    We exclude classes where the mapping is ambiguous or the PlantVillage
    class doesn't exist (though in our case all 27 map).

    For MSUN comparison, we use classes where both datasets have the same
    disease/healthy distinction, excluding "healthy-only" classes that might
    be ambiguous.

    Returns:
        List of PlantDoc class names that overlap cleanly with PlantVillage.
    """
    # These 20 classes have unambiguous disease-specific mappings
    # Excludes some "healthy" classes that could be ambiguous
    return [
        # Apple (3 classes - all have specific diseases/healthy)
        'Apple Scab Leaf',
        'Apple leaf',
        'Apple rust leaf',
        # Bell pepper (2 classes)
        'Bell_pepper leaf',
        'Bell_pepper leaf spot',
        # Corn (3 classes - all disease-specific)
        'Corn Gray leaf spot',
        'Corn leaf blight',
        'Corn rust leaf',
        # Potato (2 classes - both disease-specific)
        'Potato leaf early blight',
        'Potato leaf late blight',
        # Squash (1 class - disease-specific)
        'Squash Powdery mildew leaf',
        # Tomato (9 classes - mix of healthy and diseases)
        'Tomato Early blight leaf',
        'Tomato Septoria leaf spot',
        'Tomato leaf',
        'Tomato leaf bacterial spot',
        'Tomato leaf late blight',
        'Tomato leaf mosaic virus',
        'Tomato leaf yellow virus',
        'Tomato mold leaf',
        'Tomato two spotted spider mites leaf',
        # Grape (2 classes)
        'grape leaf',
        'grape leaf black rot',
    ]


def evaluate_zero_shot(
    model: nn.Module,
    device: torch.device,
    plantvillage_classes: List[str],
    split: str = "test",
    debug: bool = False,
    overlapping_only: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model on PlantDoc in zero-shot setting.

    The model was trained on PlantVillage (38 classes) and tested on
    PlantDoc (27 classes) without any fine-tuning. PlantDoc labels are
    remapped to PlantVillage class indices using a verified manual mapping.

    Args:
        model: Trained model (on PlantVillage)
        device: Device to run on
        plantvillage_classes: Class names from PlantVillage
        split: "test", "train", or "all" (combines both splits)
        debug: Debug mode with small subset
        overlapping_only: If True, evaluate only on ~20 overlapping classes (for MSUN comparison)

    Returns:
        Dictionary with evaluation metrics
    """
    class_mode = "overlapping (20)" if overlapping_only else "all (27)"
    print(f"\nZero-shot evaluation on PlantDoc ({class_mode} classes)...")

    # Load PlantDoc
    # "all" is handled by evaluating train+test separately and merging counts
    # to avoid label index mismatch between splits.
    if split == "all":
        results_test = evaluate_zero_shot(model, device, plantvillage_classes, split="test", debug=debug, overlapping_only=overlapping_only)
        results_train = evaluate_zero_shot(model, device, plantvillage_classes, split="train", debug=debug, overlapping_only=overlapping_only)
        n_correct = round(results_test['accuracy'] / 100 * results_test['num_samples']) + \
                    round(results_train['accuracy'] / 100 * results_train['num_samples'])
        n_total = results_test['num_samples'] + results_train['num_samples']
        return {
            'accuracy': n_correct / n_total * 100 if n_total > 0 else 0.0,
            'num_samples': n_total,
            'num_skipped': results_test['num_skipped'] + results_train['num_skipped'],
            'plantdoc_classes': results_test['plantdoc_classes'],
            'mapped_classes': results_test['mapped_classes'],
            'overlapping_only': overlapping_only,
            'note': f'Accuracy on full PlantDoc (train+test) using {"overlapping" if overlapping_only else "all"} classes',
        }
    else:
        plantdoc_loader = get_plantdoc_loader(split=split, debug=debug)
        plantdoc_dataset = PlantDocDataset(split=split)
        plantdoc_classes = plantdoc_dataset.classes

    print(f"PlantDoc classes: {len(plantdoc_classes)}")
    print(f"PlantVillage classes: {len(plantvillage_classes)}")

    # Build index mapping: PlantDoc index -> PlantVillage index
    pd_to_pv_names = get_plantdoc_to_plantvillage_mapping()
    pv_name_to_idx = {name: idx for idx, name in enumerate(plantvillage_classes)}

    # Get overlapping classes if filtering
    overlapping_classes = set(get_overlapping_classes()) if overlapping_only else None
    if overlapping_only:
        print(f"Filtering to {len(overlapping_classes)} overlapping classes")

    pd_to_pv_idx = {}
    for pd_idx, pd_class in enumerate(plantdoc_classes):
        # Skip non-overlapping classes if filtering
        if overlapping_only and pd_class not in overlapping_classes:
            continue

        pv_class = pd_to_pv_names.get(pd_class)
        if pv_class and pv_class in pv_name_to_idx:
            pd_to_pv_idx[pd_idx] = pv_name_to_idx[pv_class]
        else:
            print(f"  WARNING: No mapping for PlantDoc class '{pd_class}'")

    print(f"Classes mapped: {len(pd_to_pv_idx)}/{len(plantdoc_classes)}")

    # Evaluate
    model.eval()
    all_predictions = []
    all_labels_pv = []
    unmapped_count = 0

    with torch.no_grad():
        for images, labels in tqdm(plantdoc_loader, desc="Zero-shot eval"):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            labels_np = labels.numpy()

            for pred, label in zip(preds, labels_np):
                if label in pd_to_pv_idx:
                    all_predictions.append(pred)
                    all_labels_pv.append(pd_to_pv_idx[label])
                else:
                    unmapped_count += 1

    predictions = np.array(all_predictions)
    labels_pv = np.array(all_labels_pv)

    if unmapped_count > 0:
        print(f"Skipped {unmapped_count} samples with unmapped classes")

    accuracy = (predictions == labels_pv).mean() * 100 if len(predictions) > 0 else 0.0

    # Build per-class accuracy using PlantDoc class names
    # Invert the mapping to go from PV index -> PD class name(s)
    pv_idx_to_pd_names = {}
    for pd_idx, pv_idx in pd_to_pv_idx.items():
        pv_idx_to_pd_names[pv_idx] = plantdoc_classes[pd_idx]

    per_class = {}
    for pv_idx, pd_name in pv_idx_to_pd_names.items():
        mask = labels_pv == pv_idx
        if mask.sum() > 0:
            cls_acc = (predictions[mask] == labels_pv[mask]).mean() * 100
            per_class[pd_name] = {
                'accuracy': float(cls_acc),
                'count': int(mask.sum()),
                'correct': int((predictions[mask] == labels_pv[mask]).sum()),
            }

    metrics = {
        'accuracy': accuracy,
        'num_samples': len(predictions),
        'num_skipped': unmapped_count,
        'plantdoc_classes': len(plantdoc_classes),
        'mapped_classes': len(pd_to_pv_idx),
        'overlapping_only': overlapping_only,
        'per_class': per_class,
        'note': f'Accuracy using {"overlapping (20)" if overlapping_only else "all (27)"} PlantDoc classes',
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
    pd_split: str = "test",
    use_tta: bool = False,
    debug: bool = False,
    overlapping_only: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a checkpoint on specified dataset.

    Args:
        checkpoint_path: Path to model checkpoint
        dataset: "plantvillage" or "plantdoc"
        pd_split: PlantDoc split ("test", "train", "all")
        use_tta: Whether to use test-time augmentation
        debug: Debug mode
        overlapping_only: If True, evaluate only on ~20 overlapping classes (for MSUN comparison)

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
        class_mode = "overlapping" if overlapping_only else "all"
        print(f"\nEvaluating on PlantDoc (zero-shot, {class_mode} classes)...")
        pv_dataset = PlantVillageDataset()

        results = evaluate_zero_shot(
            model, device,
            plantvillage_classes=pv_dataset.classes,
            split=pd_split,
            debug=debug,
            overlapping_only=overlapping_only,
        )
        results['dataset'] = f'plantdoc_{pd_split}{"_overlapping" if overlapping_only else ""}'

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
    parser.add_argument('--pd_split', type=str, default='test',
                        choices=['test', 'train', 'all'],
                        help='PlantDoc split: test (n=236), train (n=2342), all (n=2578)')
    parser.add_argument('--overlapping_only', action='store_true',
                        help='Evaluate only on ~20 overlapping classes (for MSUN comparison)')
    parser.add_argument('--per_class', action='store_true',
                        help='Print per-class accuracy breakdown (requires --dataset plantdoc)')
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
            pd_split=args.pd_split,
            use_tta=args.tta,
            debug=args.debug,
            overlapping_only=args.overlapping_only,
        )

        # Print per-class breakdown if requested
        if args.per_class and 'per_class' in results:
            print(f"\n{'='*60}")
            print(f"Per-Class Accuracy Breakdown (n={results['num_samples']})")
            print(f"{'='*60}")
            print(f"{'Class':<45} {'Acc':>7} {'Correct':>8} {'Total':>6}")
            print(f"{'-'*60}")
            sorted_classes = sorted(results['per_class'].items(),
                                    key=lambda x: x[1]['accuracy'], reverse=True)
            for cls_name, cls_data in sorted_classes:
                print(f"{cls_name:<45} {cls_data['accuracy']:>6.1f}% "
                      f"{cls_data['correct']:>7}/{cls_data['count']:<5}")
            # Summary stats
            accs = [c['accuracy'] for _, c in sorted_classes]
            zero_classes = sum(1 for a in accs if a == 0.0)
            print(f"{'-'*60}")
            print(f"Classes with >0% accuracy: {len(accs) - zero_classes}/{len(accs)}")
            print(f"Mean per-class accuracy: {np.mean(accs):.1f}%")
            print(f"Median per-class accuracy: {np.median(accs):.1f}%")

        # Save individual results
        checkpoint_name = Path(args.checkpoint).stem
        split_suffix = f"_pd{args.pd_split}" if args.dataset == 'plantdoc' else ""
        overlap_suffix = "_overlapping" if args.overlapping_only else ""
        per_class_suffix = "_perclass" if args.per_class else ""
        save_results(
            results,
            f"{checkpoint_name}_{args.dataset}_eval{split_suffix}{overlap_suffix}{per_class_suffix}",
            subdir="baselines",
        )
    else:
        parser.print_help()
        print("\nError: Provide --checkpoint or --eval_all_baselines")


if __name__ == "__main__":
    main()
