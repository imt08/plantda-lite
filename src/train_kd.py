"""
Knowledge Distillation + Domain Adaptation training script.

Two-step process:
  Step 1: Train ResNet-50 teacher with transductive LMMD on PV→PD
  Step 2: Distill teacher → ShuffleNetV2 student (no MMD on student)

Usage:
    # Step 1: Train teacher
    python src/train_kd.py --step teacher

    # Step 2: Distill to student
    python src/train_kd.py --step student --teacher_checkpoint checkpoints/resnet50_teacher_lmmd_best.pth

    # Run both steps sequentially
    python src/train_kd.py --step both

    # Debug mode
    python src/train_kd.py --step both --debug
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    EPOCHS, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE, NUM_CLASSES, MMD_BATCH_SIZE, MMD_WEIGHT,
    CHECKPOINT_DIR,
)
from dataset import get_plantvillage_loaders, get_unlabeled_plantdoc_loader
from models import get_model, count_parameters
from losses import MMDLoss, LMMDLoss, KDLoss
from utils import (
    AverageMeter, accuracy, EarlyStopping, TrainingLogger, Timer,
    save_checkpoint, save_results, print_epoch_summary, get_device,
    seed_everything,
)


# =========================================================================
# Step 1: Train ResNet-50 teacher with transductive LMMD
# =========================================================================

def train_teacher(
    epochs: int = EPOCHS,
    batch_size: int = MMD_BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    lmmd_weight: float = MMD_WEIGHT,
    debug: bool = False,
) -> str:
    """
    Train ResNet-50 teacher with transductive LMMD.

    Uses ALL PlantDoc images (transductive) for LMMD alignment.
    This is what the capacity bottleneck finding says ResNet-50
    can do but ShuffleNetV2 cannot.

    Returns:
        Path to best teacher checkpoint.
    """
    seed_everything(42)
    device = get_device()
    experiment_name = "resnet50_teacher_lmmd"

    print(f"\n{'='*60}")
    print(f"Step 1: Training ResNet-50 Teacher with Transductive LMMD")
    print(f"{'='*60}")

    # Data
    train_loader, val_loader = get_plantvillage_loaders(
        batch_size=batch_size, debug=debug,
    )

    # Transductive: use ALL PlantDoc images for LMMD
    target_loader = get_unlabeled_plantdoc_loader(
        batch_size=batch_size, debug=debug, transductive=True,
    )

    # Model
    model = get_model("resnet50", num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)
    num_params = count_parameters(model)
    print(f"ResNet-50 Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    # Loss
    criterion = nn.CrossEntropyLoss()
    lmmd_loss_fn = LMMDLoss(weight=lmmd_weight, num_classes=NUM_CLASSES)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Warm-up + ramp-up schedule (same as train.py LMMD fix)
    lmmd_warmup_epochs = 5
    lmmd_rampup_epochs = 10

    # Must override patience BEFORE creating EarlyStopping object
    patience = max(patience, 20)

    # Training — early stopping only counts epochs after warm-up
    early_stopping = EarlyStopping(patience=patience, mode='max')
    logger = TrainingLogger(experiment_name)
    best_val_acc = 0.0
    total_timer = Timer()
    total_timer.start()

    print(f"\nStarting teacher training for {epochs} epochs...")
    print(f"LMMD warm-up: {lmmd_warmup_epochs} epochs CE-only, ramp over {lmmd_rampup_epochs} epochs")
    print("-" * 80)

    for epoch in range(1, epochs + 1):
        epoch_timer = Timer()
        epoch_timer.start()

        # DA weight schedule
        if epoch <= lmmd_warmup_epochs:
            da_weight = 0.0
        elif epoch <= lmmd_warmup_epochs + lmmd_rampup_epochs:
            da_weight = (epoch - lmmd_warmup_epochs) / lmmd_rampup_epochs
        else:
            da_weight = 1.0

        # Train one epoch
        model.train()
        losses = AverageMeter()
        accs = AverageMeter()
        target_iter = iter(target_loader) if da_weight > 0 else None

        pbar = tqdm(train_loader, desc=f"  Teacher Ep {epoch}", leave=False, dynamic_ncols=True)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # Single forward pass: features → classifier (reuse for LMMD)
            source_feats = model.forward_features(images)
            outputs = model.classifier(source_feats)
            loss = criterion(outputs, labels)
            acc = accuracy(outputs, labels)[0]

            # LMMD alignment (only after warm-up)
            if target_iter is not None:
                try:
                    target_images, _ = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_loader)
                    target_images, _ = next(target_iter)
                target_images = target_images.to(device)
                target_feats = model.forward_features(target_images)
                target_logits = model.classifier(target_feats)
                loss = loss + da_weight * lmmd_loss_fn(source_feats, target_feats, labels, target_logits)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.update(loss.item(), images.size(0))
            accs.update(acc, images.size(0))
            pbar.set_postfix(loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.2f}%")

        train_loss, train_acc = losses.avg, accs.avg

        # Validate
        model.eval()
        val_losses = AverageMeter()
        val_accs = AverageMeter()
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                acc = accuracy(outputs, labels)[0]
                val_losses.update(loss.item(), images.size(0))
                val_accs.update(acc, images.size(0))

        val_loss, val_acc = val_losses.avg, val_accs.avg
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        epoch_time = epoch_timer.stop()

        # Only save best after full ramp-up — partial LMMD weights aren't meaningful
        checkpoint_eligible = da_weight == 1.0
        is_best = checkpoint_eligible and (val_acc > best_val_acc)
        if is_best:
            best_val_acc = val_acc

        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time)
        print_epoch_summary(epoch, epochs, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time, is_best)
        if da_weight < 1.0:
            print(f"  [LMMD da_weight={da_weight:.2f}]")

        if is_best or epoch % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_acc,
                config={
                    'model_name': 'resnet50',
                    'use_simam': False,
                    'use_lmmd': True,
                    'mmd_transductive': True,
                    'lmmd_weight': lmmd_weight,
                    'lr': lr,
                    'batch_size': batch_size,
                },
                filename=experiment_name,
                is_best=is_best,
            )

        # Only run early stopping after warm-up — warm-up val acc is artificially high
        if checkpoint_eligible and early_stopping(val_acc):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    total_time = total_timer.stop()
    print("-" * 80)
    print(f"Teacher training completed in {total_time/60:.1f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    save_results({
        'model_name': 'resnet50',
        'use_lmmd': True,
        'mmd_transductive': True,
        'parameters': num_params,
        'best_val_acc': best_val_acc,
        'total_epochs': epoch,
        'training_time_minutes': total_time / 60,
    }, experiment_name, subdir="baselines")

    return str(CHECKPOINT_DIR / f"{experiment_name}_best.pth")


# =========================================================================
# Step 1b: Train ResNet-50 teacher with global inductive MMD
# =========================================================================

def train_teacher_mmd(
    epochs: int = EPOCHS,
    batch_size: int = MMD_BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    mmd_weight: float = MMD_WEIGHT,
    debug: bool = False,
) -> str:
    """
    Train ResNet-50 teacher with global inductive MMD.

    Uses only PD train split for alignment (inductive protocol) —
    same setup that produced our best result (28.42%) on ShuffleNetV2.
    No warm-up needed: global MMD works from epoch 1.

    Returns:
        Path to best teacher checkpoint.
    """
    seed_everything(42)
    device = get_device()
    experiment_name = "resnet50_teacher_mmd"

    print(f"\n{'='*60}")
    print(f"Step 1b: Training ResNet-50 Teacher with Global Inductive MMD")
    print(f"{'='*60}")

    # Data
    train_loader, val_loader = get_plantvillage_loaders(
        batch_size=batch_size, debug=debug,
    )

    # Inductive: PD train split only (same as our best ShuffleNetV2 experiment)
    target_loader = get_unlabeled_plantdoc_loader(
        batch_size=batch_size, debug=debug, transductive=False,
    )

    # Model
    model = get_model("resnet50", num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)
    num_params = count_parameters(model)
    print(f"ResNet-50 Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

    # Loss
    criterion = nn.CrossEntropyLoss()
    mmd_loss_fn = MMDLoss(weight=mmd_weight)
    print(f"Global MMD enabled (weight={mmd_weight}, mode=inductive)")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Training — no warm-up needed for global MMD
    early_stopping = EarlyStopping(patience=patience, mode='max')
    logger = TrainingLogger(experiment_name)
    best_val_acc = 0.0
    total_timer = Timer()
    total_timer.start()

    print(f"\nStarting teacher training for {epochs} epochs...")
    print("-" * 80)

    for epoch in range(1, epochs + 1):
        epoch_timer = Timer()
        epoch_timer.start()

        # Train one epoch
        model.train()
        losses = AverageMeter()
        accs = AverageMeter()
        target_iter = iter(target_loader)

        pbar = tqdm(train_loader, desc=f"  Teacher Ep {epoch}", leave=False, dynamic_ncols=True)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # Single forward pass: features → classifier (reuse for MMD)
            source_feats = model.forward_features(images)
            outputs = model.classifier(source_feats)
            loss = criterion(outputs, labels)
            acc = accuracy(outputs, labels)[0]

            # Global MMD alignment
            try:
                target_images, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                target_images, _ = next(target_iter)
            target_images = target_images.to(device)
            target_feats = model.forward_features(target_images)
            loss = loss + mmd_loss_fn(source_feats, target_feats)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.update(loss.item(), images.size(0))
            accs.update(acc, images.size(0))
            pbar.set_postfix(loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.2f}%")

        train_loss, train_acc = losses.avg, accs.avg

        # Validate
        model.eval()
        val_losses = AverageMeter()
        val_accs = AverageMeter()
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                acc = accuracy(outputs, labels)[0]
                val_losses.update(loss.item(), images.size(0))
                val_accs.update(acc, images.size(0))

        val_loss, val_acc = val_losses.avg, val_accs.avg
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        epoch_time = epoch_timer.stop()

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time)
        print_epoch_summary(epoch, epochs, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time, is_best)

        if is_best or epoch % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_acc,
                config={
                    'model_name': 'resnet50',
                    'use_simam': False,
                    'use_mmd': True,
                    'use_lmmd': False,
                    'mmd_transductive': False,
                    'mmd_weight': mmd_weight,
                    'lr': lr,
                    'batch_size': batch_size,
                },
                filename=experiment_name,
                is_best=is_best,
            )

        if early_stopping(val_acc):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    total_time = total_timer.stop()
    print("-" * 80)
    print(f"Teacher training completed in {total_time/60:.1f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    save_results({
        'model_name': 'resnet50',
        'use_mmd': True,
        'use_lmmd': False,
        'mmd_transductive': False,
        'parameters': num_params,
        'best_val_acc': best_val_acc,
        'total_epochs': epoch,
        'training_time_minutes': total_time / 60,
    }, experiment_name, subdir="baselines")

    return str(CHECKPOINT_DIR / f"{experiment_name}_best.pth")


# =========================================================================
# Step 2: Distill teacher → ShuffleNetV2 student
# =========================================================================

def train_student(
    teacher_checkpoint: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    temperature: float = 4.0,
    alpha: float = 0.7,
    debug: bool = False,
) -> dict:
    """
    Distill ResNet-50 teacher → ShuffleNetV2 + SimAM student.

    Student is trained on PlantVillage with teacher soft labels.
    NO MMD/LMMD loss on student — it inherits domain-adapted features
    from the teacher's soft predictions without competing objectives.

    Args:
        teacher_checkpoint: Path to trained teacher checkpoint
        temperature: KD temperature (higher = softer labels)
        alpha: Weight for KD loss vs CE loss (1.0 = pure KD)
    """
    seed_everything(42)
    device = get_device()
    experiment_name = "shufflenetv2_simam_kd"

    print(f"\n{'='*60}")
    print(f"Step 2: Distilling Teacher → ShuffleNetV2 Student")
    print(f"{'='*60}")

    # Load teacher
    print(f"\nLoading teacher from: {teacher_checkpoint}")
    teacher = get_model("resnet50", num_classes=NUM_CLASSES, pretrained=False)
    teacher_ckpt = torch.load(teacher_checkpoint, map_location=device)
    teacher.load_state_dict(teacher_ckpt['model_state_dict'])
    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    teacher_val_acc = teacher_ckpt.get('val_acc', 0)
    print(f"Teacher Val Acc: {teacher_val_acc:.2f}%")
    print(f"Teacher Params: {count_parameters(teacher):,}")

    # Student: fresh ShuffleNetV2 + SimAM
    student = get_model("shufflenetv2", num_classes=NUM_CLASSES, pretrained=True, use_simam=True)
    student = student.to(device)
    num_params = count_parameters(student)
    print(f"Student Params: {num_params:,} ({num_params/1e6:.2f}M)")

    # Data — standard PV training, no target domain needed
    train_loader, val_loader = get_plantvillage_loaders(
        batch_size=batch_size, debug=debug,
    )

    # KD loss
    kd_loss_fn = KDLoss(temperature=temperature, alpha=alpha)

    # Optimizer
    optimizer = optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    ce_criterion = nn.CrossEntropyLoss()

    # Training
    early_stopping = EarlyStopping(patience=patience, mode='max')
    logger = TrainingLogger(experiment_name)
    best_val_acc = 0.0
    total_timer = Timer()
    total_timer.start()

    print(f"\nStarting student distillation for {epochs} epochs...")
    print(f"KD Temperature: {temperature}, Alpha: {alpha}")
    print("-" * 80)

    for epoch in range(1, epochs + 1):
        epoch_timer = Timer()
        epoch_timer.start()

        # Train
        student.train()
        losses = AverageMeter()
        accs = AverageMeter()

        pbar = tqdm(train_loader, desc=f"  Student Ep {epoch}", leave=False, dynamic_ncols=True)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # Student forward
            student_logits = student(images)

            # Teacher forward (no grad)
            with torch.no_grad():
                teacher_logits = teacher(images)

            # KD loss
            loss = kd_loss_fn(student_logits, teacher_logits, labels)
            acc = accuracy(student_logits, labels)[0]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.update(loss.item(), images.size(0))
            accs.update(acc, images.size(0))
            pbar.set_postfix(loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.2f}%")

        train_loss, train_acc = losses.avg, accs.avg

        # Validate (standard CE accuracy)
        student.eval()
        val_losses = AverageMeter()
        val_accs = AverageMeter()
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = student(images)
                loss = ce_criterion(outputs, labels)
                acc = accuracy(outputs, labels)[0]
                val_losses.update(loss.item(), images.size(0))
                val_accs.update(acc, images.size(0))

        val_loss, val_acc = val_losses.avg, val_accs.avg
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        epoch_time = epoch_timer.stop()

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time)
        print_epoch_summary(epoch, epochs, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time, is_best)

        if is_best or epoch % 10 == 0:
            save_checkpoint(
                student, optimizer, epoch, val_acc,
                config={
                    'model_name': 'shufflenetv2',
                    'use_simam': True,
                    'use_kd': True,
                    'teacher_checkpoint': teacher_checkpoint,
                    'kd_temperature': temperature,
                    'kd_alpha': alpha,
                    'lr': lr,
                    'batch_size': batch_size,
                },
                filename=experiment_name,
                is_best=is_best,
            )

        if early_stopping(val_acc):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    total_time = total_timer.stop()
    print("-" * 80)
    print(f"Student distillation completed in {total_time/60:.1f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")

    results = {
        'model_name': 'shufflenetv2',
        'use_simam': True,
        'use_kd': True,
        'teacher_checkpoint': teacher_checkpoint,
        'kd_temperature': temperature,
        'kd_alpha': alpha,
        'parameters': num_params,
        'best_val_acc': best_val_acc,
        'total_epochs': epoch,
        'training_time_minutes': total_time / 60,
    }
    save_results(results, experiment_name, subdir="baselines")
    return results


def main():
    parser = argparse.ArgumentParser(description="KD+DA Training for PlantDA-Lite")
    parser.add_argument('--step', type=str, required=True,
                        choices=['teacher', 'teacher_mmd', 'student', 'both'],
                        help='Which step to run: '
                             'teacher = ResNet-50 + LMMD (transductive), '
                             'teacher_mmd = ResNet-50 + global MMD (inductive), '
                             'student = distill from teacher, '
                             'both = teacher + student sequentially')
    parser.add_argument('--teacher_checkpoint', type=str, default=None,
                        help='Path to teacher checkpoint (required for --step student)')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch_size', type=int, default=MMD_BATCH_SIZE,
                        help='Batch size (default: 128 for MMD compatibility)')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--lmmd_weight', type=float, default=MMD_WEIGHT,
                        help='LMMD/MMD weight for teacher training')
    parser.add_argument('--temperature', type=float, default=4.0,
                        help='KD temperature')
    parser.add_argument('--alpha', type=float, default=0.7,
                        help='KD alpha (weight for soft vs hard labels)')
    parser.add_argument('--debug', action='store_true')

    args = parser.parse_args()

    teacher_path = args.teacher_checkpoint

    if args.step == 'teacher':
        teacher_path = train_teacher(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lmmd_weight=args.lmmd_weight,
            debug=args.debug,
        )
        print(f"\nTeacher (LMMD) checkpoint saved to: {teacher_path}")

    elif args.step == 'teacher_mmd':
        teacher_path = train_teacher_mmd(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            mmd_weight=args.lmmd_weight,
            debug=args.debug,
        )
        print(f"\nTeacher (MMD) checkpoint saved to: {teacher_path}")

    elif args.step == 'both':
        teacher_path = train_teacher_mmd(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            mmd_weight=args.lmmd_weight,
            debug=args.debug,
        )
        print(f"\nTeacher (MMD) checkpoint saved to: {teacher_path}")

    if args.step == 'student' or args.step == 'both':
        if teacher_path is None:
            print("ERROR: --teacher_checkpoint required for student step")
            sys.exit(1)

        results = train_student(
            teacher_checkpoint=teacher_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=args.temperature,
            alpha=args.alpha,
            debug=args.debug,
        )
        print(f"\nStudent Results:")
        print(f"  Best Val Acc: {results['best_val_acc']:.2f}%")
        print(f"  Parameters: {results['parameters']/1e6:.2f}M")

    print("\nDone! Evaluate with:")
    print("  python src/evaluate.py --checkpoint checkpoints/<name>_best.pth --dataset plantdoc --pd_split test --overlapping_only --per_class")


if __name__ == "__main__":
    main()
