"""
Training script for PlantDA-Lite models.

Usage:
    # Train baseline MobileNetV3-Small
    python train.py --model mobilenetv3_small --epochs 50

    # Train with SimAM attention
    python train.py --model mobilenetv3_small --use_simam --epochs 50

    # Train with augmentations
    python train.py --model mobilenetv3_small --use_simam --use_randaugment --use_cutmix

    # Debug mode (small subset)
    python train.py --model mobilenetv3_small --debug

    # Run predefined experiment
    python train.py --experiment baseline_mobilenetv3
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    LR_SCHEDULER,
    LR_STEP_SIZE,
    LR_GAMMA,
    NUM_CLASSES,
    get_experiment_config,
    list_experiments,
)
from dataset import get_plantvillage_loaders
from models import get_model, count_parameters
from augmentations import cutmix_data, cutmix_criterion
from losses import MMDLoss, LMMDLoss
from utils import (
    AverageMeter,
    accuracy,
    EarlyStopping,
    TrainingLogger,
    Timer,
    save_checkpoint,
    save_results,
    print_epoch_summary,
    get_device,
    seed_everything,
)


def train_one_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_cutmix: bool = False,
    cutmix_alpha: float = 1.0,
    cutmix_prob: float = 0.5,
    mmd_loss_fn=None,
    target_loader=None,
) -> tuple:
    """
    Train for one epoch.

    Returns:
        Tuple of (average loss, average accuracy)
    """
    model.train()
    losses = AverageMeter()
    accs = AverageMeter()

    # Infinite iterator over target domain if using MMD
    target_iter = iter(target_loader) if (mmd_loss_fn is not None and target_loader is not None) else None

    pbar = tqdm(train_loader, desc="  Training", leave=False, dynamic_ncols=True)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # Apply CutMix with probability
        if use_cutmix and torch.rand(1).item() < cutmix_prob:
            mixed_images, labels_a, labels_b, lam = cutmix_data(images, labels, cutmix_alpha)
            outputs = model(mixed_images)
            loss = cutmix_criterion(criterion, outputs, labels_a, labels_b, lam)
            acc = lam * accuracy(outputs, labels_a)[0] + (1 - lam) * accuracy(outputs, labels_b)[0]
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            acc = accuracy(outputs, labels)[0]

        # Domain adaptation loss (MMD or LMMD)
        # Always uses original unmixed images/labels — CutMix should not
        # corrupt DA feature alignment or LMMD class membership.
        if target_iter is not None:
            try:
                target_images, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                target_images, _ = next(target_iter)
            target_images = target_images.to(device)
            source_feats = model.forward_features(images)
            target_feats = model.forward_features(target_images)
            if isinstance(mmd_loss_fn, LMMDLoss):
                # LMMD needs original source labels and target logits
                target_logits = model.classifier(target_feats)
                loss = loss + mmd_loss_fn(source_feats, target_feats, labels, target_logits)
            else:
                loss = loss + mmd_loss_fn(source_feats, target_feats)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update metrics
        losses.update(loss.item(), images.size(0))
        accs.update(acc, images.size(0))
        pbar.set_postfix(loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.2f}%")

    return losses.avg, accs.avg


def validate(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    """
    Validate the model.

    Returns:
        Tuple of (average loss, average accuracy)
    """
    model.eval()
    losses = AverageMeter()
    accs = AverageMeter()

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            acc = accuracy(outputs, labels)[0]

            losses.update(loss.item(), images.size(0))
            accs.update(acc, images.size(0))

    return losses.avg, accs.avg


def train(
    model_name: str = "mobilenetv3_small",
    use_simam: bool = False,
    use_randaugment: bool = False,
    use_cutmix: bool = False,
    use_mmd: bool = False,
    use_lmmd: bool = False,
    use_bgswap: bool = False,
    mmd_weight: float = 0.1,
    mmd_transductive: bool = False,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    debug: bool = False,
    experiment_name: str = None,
) -> dict:
    """
    Main training function.

    Args:
        model_name: Name of the model architecture
        use_simam: Whether to use SimAM attention
        use_randaugment: Whether to use RandAugment
        use_cutmix: Whether to use CutMix
        use_mmd: Whether to use MMD domain adaptation
        use_bgswap: Whether to use background swap augmentation
        mmd_weight: Weight for MMD loss
        mmd_transductive: If True, use ALL PlantDoc images for MMD (transductive/MSUN-style).
                          If False, use only train split (inductive protocol).
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        weight_decay: Weight decay
        patience: Early stopping patience
        debug: If True, use small subset for testing
        experiment_name: Name for logging and checkpoints

    Returns:
        Dictionary with training results
    """
    # Set seed for reproducibility
    seed_everything(42)

    # Device setup
    device = get_device()

    # Generate experiment name if not provided
    if experiment_name is None:
        components = [model_name]
        if use_simam:
            components.append("simam")
        if use_randaugment:
            components.append("randaug")
        if use_cutmix:
            components.append("cutmix")
        if use_bgswap:
            components.append("bgswap")
        if use_lmmd:
            components.append("lmmd")
        elif use_mmd:
            components.append("mmd")
        if (use_mmd or use_lmmd) and mmd_transductive:
            components.append("transductive")
        experiment_name = "_".join(components)

    print(f"\n{'='*60}")
    print(f"Training: {experiment_name}")
    print(f"{'='*60}")

    # Data loaders
    print("\nLoading data...")
    train_loader, val_loader = get_plantvillage_loaders(
        batch_size=batch_size,
        use_randaugment=use_randaugment,
        use_bgswap=use_bgswap,
        debug=debug,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Domain adaptation: load unlabeled PlantDoc for target domain
    target_loader = None
    mmd_loss_fn = None
    if use_mmd or use_lmmd:
        from dataset import get_unlabeled_plantdoc_loader
        target_loader = get_unlabeled_plantdoc_loader(
            batch_size=batch_size,
            debug=debug,
            transductive=mmd_transductive,
        )
        mode = "transductive (all PD)" if mmd_transductive else "inductive (PD train only)"
        if use_lmmd:
            mmd_loss_fn = LMMDLoss(weight=mmd_weight, num_classes=NUM_CLASSES)
            print(f"LMMD enabled (weight={mmd_weight}, mode={mode}), target batches: {len(target_loader)}")
        else:
            mmd_loss_fn = MMDLoss(weight=mmd_weight)
            print(f"MMD enabled (weight={mmd_weight}, mode={mode}), target batches: {len(target_loader)}")

    # Model
    print(f"\nCreating model: {model_name} (SimAM: {use_simam})")
    model = get_model(model_name, num_classes=NUM_CLASSES, pretrained=True, use_simam=use_simam)
    model = model.to(device)
    num_params = count_parameters(model)
    print(f"Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Learning rate scheduler
    if LR_SCHEDULER == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    else:
        scheduler = StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)

    # Early stopping
    early_stopping = EarlyStopping(patience=patience, mode='max')

    # Logger
    logger = TrainingLogger(experiment_name)

    # Training loop
    print(f"\nStarting training for {epochs} epochs...")
    print("-" * 80)

    best_val_acc = 0.0
    total_timer = Timer()
    total_timer.start()

    for epoch in range(1, epochs + 1):
        epoch_timer = Timer()
        epoch_timer.start()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            use_cutmix=use_cutmix,
            mmd_loss_fn=mmd_loss_fn,
            target_loader=target_loader,
        )

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Update scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_time = epoch_timer.stop()

        # Check if best
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        # Log
        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time)
        print_epoch_summary(epoch, epochs, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time, is_best)

        # Save checkpoint
        if is_best or epoch % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_acc,
                config={
                    'model_name': model_name,
                    'use_simam': use_simam,
                    'use_randaugment': use_randaugment,
                    'use_cutmix': use_cutmix,
                    'use_mmd': use_mmd,
                    'use_lmmd': use_lmmd,
                    'use_bgswap': use_bgswap,
                    'mmd_transductive': mmd_transductive,
                    'lr': lr,
                    'batch_size': batch_size,
                },
                filename=experiment_name,
                is_best=is_best,
            )

        # Early stopping
        if early_stopping(val_acc):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    total_time = total_timer.stop()
    print("-" * 80)
    print(f"Training completed in {total_time/60:.1f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    # Prepare results
    results = {
        'model_name': model_name,
        'use_simam': use_simam,
        'use_randaugment': use_randaugment,
        'use_cutmix': use_cutmix,
        'use_mmd': use_mmd,
        'use_lmmd': use_lmmd,
        'use_bgswap': use_bgswap,
        'mmd_transductive': mmd_transductive,
        'parameters': num_params,
        'best_val_acc': best_val_acc,
        'final_train_acc': train_acc,
        'final_val_acc': val_acc,
        'total_epochs': epoch,
        'training_time_minutes': total_time / 60,
        'training_history': logger.get_history(),
    }

    # Save results
    save_results(results, experiment_name, subdir="baselines")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train PlantDA-Lite models")

    # Model arguments
    parser.add_argument('--model', type=str, default='mobilenetv3_small',
                        choices=['mobilenetv3_small', 'ghostnet', 'shufflenetv2', 'resnet50'],
                        help='Model architecture')
    parser.add_argument('--use_simam', action='store_true',
                        help='Add SimAM attention module')

    # Augmentation arguments
    parser.add_argument('--use_randaugment', action='store_true',
                        help='Use RandAugment')
    parser.add_argument('--use_cutmix', action='store_true',
                        help='Use CutMix')
    parser.add_argument('--use_bgswap', action='store_true',
                        help='Use background swap augmentation (requires pre-computed masks)')
    parser.add_argument('--use_mmd', action='store_true',
                        help='Use MMD domain adaptation loss with unlabeled PlantDoc')
    parser.add_argument('--use_lmmd', action='store_true',
                        help='Use LMMD (class-conditional MMD) instead of global MMD')
    parser.add_argument('--mmd_weight', type=float, default=0.1,
                        help='Weight for MMD/LMMD loss (default: 0.1)')
    parser.add_argument('--mmd_transductive', action='store_true',
                        help='Use ALL PlantDoc images for MMD (transductive/MSUN-style). '
                             'Default uses only train split (inductive protocol).')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY,
                        help='Weight decay')
    parser.add_argument('--patience', type=int, default=EARLY_STOPPING_PATIENCE,
                        help='Early stopping patience')

    # Experiment arguments
    parser.add_argument('--experiment', type=str, default=None,
                        choices=list_experiments(),
                        help='Run predefined experiment configuration')
    parser.add_argument('--name', type=str, default=None,
                        help='Custom experiment name')

    # Debug
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode with small subset')

    args = parser.parse_args()

    # If running predefined experiment
    if args.experiment:
        print(f"Running predefined experiment: {args.experiment}")
        config = get_experiment_config(args.experiment)
        results = train(
            model_name=config['model'],
            use_simam=config.get('use_simam', False),
            use_randaugment=config.get('use_randaugment', False),
            use_cutmix=config.get('use_cutmix', False),
            use_bgswap=config.get('use_bgswap', False),
            use_mmd=config.get('use_mmd', False),
            use_lmmd=config.get('use_lmmd', False),
            mmd_weight=config.get('mmd_weight', 0.1),
            mmd_transductive=config.get('mmd_transductive', False),
            epochs=config.get('epochs', EPOCHS),
            batch_size=config.get('batch_size', BATCH_SIZE),
            lr=config.get('lr', LEARNING_RATE),
            patience=config.get('early_stopping_patience', EARLY_STOPPING_PATIENCE),
            debug=args.debug,
            experiment_name=args.experiment,
        )
    else:
        # Run with command line arguments
        results = train(
            model_name=args.model,
            use_simam=args.use_simam,
            use_randaugment=args.use_randaugment,
            use_cutmix=args.use_cutmix,
            use_bgswap=args.use_bgswap,
            use_mmd=args.use_mmd,
            use_lmmd=args.use_lmmd,
            mmd_weight=args.mmd_weight,
            mmd_transductive=args.mmd_transductive,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            debug=args.debug,
            experiment_name=args.name,
        )

    print(f"\nFinal Results:")
    print(f"  Best Validation Accuracy: {results['best_val_acc']:.2f}%")
    print(f"  Parameters: {results['parameters']/1e6:.2f}M")


if __name__ == "__main__":
    main()
