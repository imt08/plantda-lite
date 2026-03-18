"""
Utility functions: logging, checkpointing, metrics, and visualization.
"""

import os
import json
import csv
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score

try:
    from config import CHECKPOINT_DIR, RESULTS_DIR
except ImportError:
    from .config import CHECKPOINT_DIR, RESULTS_DIR


# =============================================================================
# Checkpointing
# =============================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    config: dict,
    filename: str,
    is_best: bool = False,
) -> str:
    """
    Save model checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        val_acc: Validation accuracy
        config: Training configuration
        filename: Checkpoint filename (without extension)
        is_best: Whether this is the best model so far

    Returns:
        Path to saved checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'config': config,
        'timestamp': datetime.now().isoformat(),
    }

    # Save checkpoint
    checkpoint_path = CHECKPOINT_DIR / f"{filename}.pth"
    torch.save(checkpoint, checkpoint_path)

    # Save best model separately
    if is_best:
        best_path = CHECKPOINT_DIR / f"{filename}_best.pth"
        torch.save(checkpoint, best_path)
        print(f"  Saved best model: {best_path}")

    return str(checkpoint_path)


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device('cpu'),
) -> Dict[str, Any]:
    """
    Load model checkpoint.

    Args:
        filepath: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        device: Device to load to

    Returns:
        Checkpoint dictionary with metadata
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint


# =============================================================================
# Metrics
# =============================================================================

class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> List[float]:
    """
    Compute top-k accuracy.

    Args:
        output: Model predictions (B, num_classes)
        target: Ground truth labels (B,)
        topk: Tuple of k values

    Returns:
        List of accuracies for each k
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive metrics.

    Args:
        predictions: Predicted class indices
        labels: Ground truth labels
        class_names: Optional list of class names

    Returns:
        Dictionary with accuracy, F1, confusion matrix, etc.
    """
    acc = (predictions == labels).mean() * 100
    f1_macro = f1_score(labels, predictions, average='macro') * 100
    f1_weighted = f1_score(labels, predictions, average='weighted') * 100

    cm = confusion_matrix(labels, predictions)

    metrics = {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'confusion_matrix': cm.tolist(),
        'num_samples': len(labels),
    }

    if class_names is not None:
        report = classification_report(labels, predictions, target_names=class_names, output_dict=True)
        metrics['classification_report'] = report

    return metrics


# =============================================================================
# Logging
# =============================================================================

class TrainingLogger:
    """Logger for training metrics."""

    def __init__(self, experiment_name: str, log_dir: Optional[Path] = None):
        self.experiment_name = experiment_name
        self.log_dir = log_dir or RESULTS_DIR / "training_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.log_dir / f"{experiment_name}_train.csv"
        self.history = []

        # Initialize CSV file
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr', 'time'])

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        lr: float,
        epoch_time: float,
    ):
        """Log metrics for one epoch."""
        row = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'lr': lr,
            'time': epoch_time,
        }
        self.history.append(row)

        # Append to CSV
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time])

    def get_history(self) -> List[Dict]:
        """Get full training history."""
        return self.history


def save_results(
    results: Dict[str, Any],
    experiment_name: str,
    subdir: str = "baselines",
) -> str:
    """
    Save experiment results to JSON.

    Args:
        results: Dictionary of results
        experiment_name: Name of the experiment
        subdir: Subdirectory in results folder

    Returns:
        Path to saved file
    """
    results_dir = RESULTS_DIR / subdir
    results_dir.mkdir(parents=True, exist_ok=True)

    filepath = results_dir / f"{experiment_name}.json"

    # Add metadata
    results['experiment_name'] = experiment_name
    results['timestamp'] = datetime.now().isoformat()

    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {filepath}")
    return str(filepath)


def load_results(experiment_name: str, subdir: str = "baselines") -> Dict[str, Any]:
    """Load experiment results from JSON."""
    filepath = RESULTS_DIR / subdir / f"{experiment_name}.json"

    with open(filepath, 'r') as f:
        return json.load(f)


# =============================================================================
# Early Stopping
# =============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max'):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for accuracy, 'min' for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """
        Check if training should stop.

        Args:
            value: Current metric value (accuracy or loss)

        Returns:
            True if training should stop
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == 'max':
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


# =============================================================================
# Timer
# =============================================================================

class Timer:
    """Simple timer for measuring execution time."""

    def __init__(self):
        self.start_time = None
        self.elapsed = 0

    def start(self):
        self.start_time = time.time()

    def stop(self):
        if self.start_time is not None:
            self.elapsed = time.time() - self.start_time
            self.start_time = None
        return self.elapsed

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


# =============================================================================
# Progress Display
# =============================================================================

def print_epoch_summary(
    epoch: int,
    total_epochs: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    lr: float,
    epoch_time: float,
    is_best: bool = False,
):
    """Print formatted epoch summary."""
    best_marker = " *" if is_best else ""
    print(
        f"Epoch [{epoch:3d}/{total_epochs}] | "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%{best_marker} | "
        f"LR: {lr:.6f} | Time: {epoch_time:.1f}s"
    )


def print_results_table(results: Dict[str, Dict[str, float]]):
    """Print results as a formatted table."""
    print("\n" + "=" * 80)
    print(f"{'Model':<25} {'PlantVillage Acc':>18} {'PlantDoc Acc':>18} {'Params':>12}")
    print("=" * 80)

    for model_name, metrics in results.items():
        pv_acc = metrics.get('plantvillage_acc', 0)
        pd_acc = metrics.get('plantdoc_acc', 0)
        params = metrics.get('parameters', 0)
        params_str = f"{params/1e6:.2f}M" if params > 0 else "N/A"
        print(f"{model_name:<25} {pv_acc:>17.2f}% {pd_acc:>17.2f}% {params_str:>12}")

    print("=" * 80)


# =============================================================================
# Device Setup
# =============================================================================

def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def seed_everything(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")

    # Test AverageMeter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i)
    print(f"AverageMeter: avg={meter.avg:.2f}")

    # Test EarlyStopping
    es = EarlyStopping(patience=3)
    for val in [0.5, 0.6, 0.7, 0.65, 0.64, 0.63]:
        stop = es(val)
        print(f"Value: {val}, Counter: {es.counter}, Stop: {stop}")

    # Test Timer
    with Timer() as t:
        time.sleep(0.1)
    print(f"Timer: {t.elapsed:.3f}s")

    # Test device
    device = get_device()
    print(f"Device: {device}")
