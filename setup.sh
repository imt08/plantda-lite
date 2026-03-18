#!/bin/bash
# =============================================================================
# PlantDA-Lite GPU Instance Setup Script
# Run this after cloning the repo on a new GPU instance
# =============================================================================

set -e  # Exit on error

echo "=============================================="
echo "PlantDA-Lite Setup Script"
echo "=============================================="

# -----------------------------------------------------------------------------
# 1. Install Python dependencies
# -----------------------------------------------------------------------------
echo ""
echo "[1/4] Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# -----------------------------------------------------------------------------
# 2. Setup Kaggle credentials (if not already done)
# -----------------------------------------------------------------------------
echo ""
echo "[2/4] Checking Kaggle credentials..."

if [ -f ~/.kaggle/kaggle.json ]; then
    echo "Kaggle credentials found."
else
    echo "WARNING: Kaggle credentials not found!"
    echo "To download datasets, create ~/.kaggle/kaggle.json with your API key"
    echo "Get your key from: https://www.kaggle.com/settings/account"
    echo ""
    echo "Example setup:"
    echo '  mkdir -p ~/.kaggle'
    echo '  echo '\''{"username":"YOUR_USERNAME","key":"YOUR_KEY"}'\'' > ~/.kaggle/kaggle.json'
    echo '  chmod 600 ~/.kaggle/kaggle.json'
fi

# -----------------------------------------------------------------------------
# 3. Download datasets
# -----------------------------------------------------------------------------
echo ""
echo "[3/4] Downloading datasets..."

# Create data directories
mkdir -p data/plantvillage
mkdir -p data/plantdoc

# Download PlantVillage from Kaggle
if [ -d "data/plantvillage/train" ] || [ -d "data/plantvillage/New Plant Diseases Dataset(Augmented)" ]; then
    echo "PlantVillage dataset already exists, skipping download."
else
    echo "Downloading PlantVillage dataset..."
    if command -v kaggle &> /dev/null && [ -f ~/.kaggle/kaggle.json ]; then
        kaggle datasets download -d vipoooool/new-plant-diseases-dataset -p data/
        echo "Extracting PlantVillage..."
        unzip -q data/new-plant-diseases-dataset.zip -d data/
        # Move to expected location
        if [ -d "data/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train" ]; then
            mv "data/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train"/* data/plantvillage/
        fi
        rm -f data/new-plant-diseases-dataset.zip
        echo "PlantVillage dataset ready."
    else
        echo "WARNING: Cannot download PlantVillage - Kaggle not configured"
        echo "Manual download: https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset"
    fi
fi

# Download PlantDoc
if [ -d "data/plantdoc/test" ]; then
    echo "PlantDoc dataset already exists, skipping download."
else
    echo "Downloading PlantDoc dataset..."
    # PlantDoc is available on GitHub
    if command -v git &> /dev/null; then
        git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git data/plantdoc_temp
        mv data/plantdoc_temp/test data/plantdoc/test
        mv data/plantdoc_temp/train data/plantdoc/train 2>/dev/null || true
        rm -rf data/plantdoc_temp
        echo "PlantDoc dataset ready."
    else
        echo "WARNING: Cannot download PlantDoc - git not found"
        echo "Manual download: https://github.com/pratikkayal/PlantDoc-Dataset"
    fi
fi

# -----------------------------------------------------------------------------
# 4. Verify setup
# -----------------------------------------------------------------------------
echo ""
echo "[4/4] Verifying setup..."

# Check GPU
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# Check datasets
echo ""
echo "Dataset status:"
if [ -d "data/plantvillage" ]; then
    PV_COUNT=$(find data/plantvillage -name "*.jpg" -o -name "*.JPG" -o -name "*.png" 2>/dev/null | wc -l)
    echo "  PlantVillage: $PV_COUNT images"
else
    echo "  PlantVillage: NOT FOUND"
fi

if [ -d "data/plantdoc" ]; then
    PD_COUNT=$(find data/plantdoc -name "*.jpg" -o -name "*.JPG" -o -name "*.png" 2>/dev/null | wc -l)
    echo "  PlantDoc: $PD_COUNT images"
else
    echo "  PlantDoc: NOT FOUND"
fi

# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
echo ""
echo "=============================================="
echo "Setup complete!"
echo "=============================================="
echo ""
echo "Quick start commands:"
echo ""
echo "  # Train baseline MobileNetV3-Small"
echo "  python src/train.py --model mobilenetv3_small --epochs 50"
echo ""
echo "  # Train with SimAM attention"
echo "  python src/train.py --model mobilenetv3_small --use_simam"
echo ""
echo "  # Debug mode (small subset, for testing)"
echo "  python src/train.py --model mobilenetv3_small --debug"
echo ""
echo "  # Evaluate on PlantDoc (zero-shot)"
echo "  python src/evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantdoc"
echo ""
