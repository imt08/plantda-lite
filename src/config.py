"""
Configuration settings for PlantDA-Lite experiments.
"""

import os
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
PLANTVILLAGE_DIR = DATA_DIR / "plantvillage"
PLANTDOC_DIR = DATA_DIR / "plantdoc"

# Output paths
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# Create directories if they don't exist
CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
(RESULTS_DIR / "baselines").mkdir(exist_ok=True)
(RESULTS_DIR / "ablations").mkdir(exist_ok=True)
(RESULTS_DIR / "training_logs").mkdir(exist_ok=True)
(RESULTS_DIR / "figures").mkdir(exist_ok=True)

# =============================================================================
# Dataset Settings
# =============================================================================

# PlantVillage has 38 classes (plant-disease combinations)
NUM_CLASSES = 38

# Image settings
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization
STD = [0.229, 0.224, 0.225]

# Data split
VAL_SPLIT = 0.1  # 10% of PlantVillage for validation

# =============================================================================
# Training Settings
# =============================================================================

# General
BATCH_SIZE = 256
NUM_WORKERS = 48
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Early stopping
EARLY_STOPPING_PATIENCE = 10

# Learning rate scheduler
LR_SCHEDULER = "cosine"  # "cosine" or "step"
LR_STEP_SIZE = 10
LR_GAMMA = 0.1

# =============================================================================
# Model Settings
# =============================================================================

AVAILABLE_MODELS = [
    "mobilenetv3_small",
    "ghostnet",
    "shufflenetv2",
    "mobilenetv3_small_simam",
    "ghostnet_simam",
    "shufflenetv2_simam",
]

# =============================================================================
# Augmentation Settings
# =============================================================================

# RandAugment
RANDAUGMENT_N = 2  # Number of augmentation transforms to apply
RANDAUGMENT_M = 9  # Magnitude of augmentations (0-30)

# CutMix
CUTMIX_ALPHA = 1.0  # Beta distribution parameter
CUTMIX_PROB = 0.5   # Probability of applying CutMix

# =============================================================================
# Domain Adaptation Settings (Day 2)
# =============================================================================

# MMD Loss
MMD_WEIGHT = 0.1  # Weight for MMD loss term
MMD_KERNEL = "rbf"  # Kernel type: "rbf" or "linear"
MMD_BATCH_SIZE = 128  # Smaller batch for MMD (O(n²) kernel computation)

# =============================================================================
# Debug Mode
# =============================================================================

DEBUG_MAX_SAMPLES = 100  # Number of samples to use in debug mode

# =============================================================================
# Experiment Configurations
# =============================================================================

def get_experiment_config(experiment_name: str) -> dict:
    """Get configuration for specific experiments."""

    base_config = {
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    }

    experiments = {
        # Day 1: Baselines
        "baseline_mobilenetv3": {
            **base_config,
            "model": "mobilenetv3_small",
            "use_simam": False,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": False,
        },
        "baseline_ghostnet": {
            **base_config,
            "model": "ghostnet",
            "use_simam": False,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": False,
        },
        "baseline_shufflenetv2": {
            **base_config,
            "model": "shufflenetv2",
            "use_simam": False,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": False,
        },

        # Day 1: SimAM variants
        "simam_mobilenetv3": {
            **base_config,
            "model": "mobilenetv3_small",
            "use_simam": True,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": False,
        },

        # Day 2: Augmentation experiments
        "augment_randaugment": {
            **base_config,
            "model": "mobilenetv3_small",
            "use_simam": True,
            "use_randaugment": True,
            "use_cutmix": False,
            "use_mmd": False,
        },
        "augment_cutmix": {
            **base_config,
            "model": "mobilenetv3_small",
            "use_simam": True,
            "use_randaugment": False,
            "use_cutmix": True,
            "use_mmd": False,
        },
        "augment_full": {
            **base_config,
            "model": "mobilenetv3_small",
            "use_simam": True,
            "use_randaugment": True,
            "use_cutmix": True,
            "use_mmd": False,
        },

        # Day 2: Domain adaptation (smaller batch size for O(n²) MMD kernel)
        "mmd_only": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "mobilenetv3_small",
            "use_simam": False,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": True,
            "mmd_weight": MMD_WEIGHT,
        },
        "full_model": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "mobilenetv3_small",
            "use_simam": True,
            "use_randaugment": True,
            "use_cutmix": True,
            "use_mmd": True,
            "mmd_weight": MMD_WEIGHT,
        },
        # ShuffleNetV2 MMD experiments (best baseline from Day 1)
        "shufflenetv2_simam_mmd": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "shufflenetv2",
            "use_simam": True,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": True,
            "mmd_weight": MMD_WEIGHT,
        },
        "shufflenetv2_full": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "shufflenetv2",
            "use_simam": True,
            "use_randaugment": True,
            "use_cutmix": True,
            "use_mmd": True,
            "mmd_weight": MMD_WEIGHT,
        },

        # Day 4+: Transductive MMD (MSUN-style, for fair comparison)
        # Uses ALL PlantDoc images for MMD alignment (train + test combined)
        "shufflenetv2_simam_mmd_transductive": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "shufflenetv2",
            "use_simam": True,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_mmd": True,
            "mmd_weight": MMD_WEIGHT,
            "mmd_transductive": True,
        },

        # LMMD experiments (class-conditional MMD)
        "shufflenetv2_simam_lmmd": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "shufflenetv2",
            "use_simam": True,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_lmmd": True,
            "mmd_weight": MMD_WEIGHT,
            "lmmd_warmup_epochs": 5,
            "lmmd_rampup_epochs": 10,
            "early_stopping_patience": 20,
        },
        "shufflenetv2_simam_lmmd_transductive": {
            **base_config,
            "batch_size": MMD_BATCH_SIZE,
            "model": "shufflenetv2",
            "use_simam": True,
            "use_randaugment": False,
            "use_cutmix": False,
            "use_lmmd": True,
            "mmd_weight": MMD_WEIGHT,
            "mmd_transductive": True,
            "lmmd_warmup_epochs": 5,
            "lmmd_rampup_epochs": 10,
            "early_stopping_patience": 20,
        },
    }

    if experiment_name not in experiments:
        raise ValueError(f"Unknown experiment: {experiment_name}. Available: {list(experiments.keys())}")

    return experiments[experiment_name]


def list_experiments():
    """List all available experiment configurations."""
    return [
        "baseline_mobilenetv3",
        "baseline_ghostnet",
        "baseline_shufflenetv2",
        "simam_mobilenetv3",
        "augment_randaugment",
        "augment_cutmix",
        "augment_full",
        "mmd_only",
        "full_model",
        "shufflenetv2_simam_mmd",
        "shufflenetv2_full",
        "shufflenetv2_simam_mmd_transductive",
        "shufflenetv2_simam_lmmd",
        "shufflenetv2_simam_lmmd_transductive",
    ]
