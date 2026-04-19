# Development & Training Workflow

## Overview

This project uses a **local development + cloud GPU training** workflow to minimize costs while maintaining productivity.

| Task | Where | Cost |
|------|-------|------|
| Writing/debugging code | Local PC | $0 |
| Testing code (small batch) | Local PC | $0 |
| Full training runs | Vast.ai A100 | $0.67/hr |
| Analyzing results | Local PC | $0 |
| Writing paper | Local PC | $0 |

---

## Storage Strategy

### What Goes Where

| Asset | Storage | Reason |
|-------|---------|--------|
| Code (`src/`) | GitHub | Version control, easy clone on GPU |
| Results (`results/`) | GitHub | Small files (KB), needed for paper |
| Configs (`configs/`) | GitHub | Reproducibility |
| Checkpoints (`checkpoints/`) | Google Drive | Too large for GitHub (10-20 MB each) |
| Datasets (`data/`) | Kaggle (re-download) | Too large, fast download via Kaggle CLI |

### .gitignore Rules

**Tracked (committed to GitHub):**
- `src/` - All code
- `results/` - Metrics, logs, CSVs
- `configs/` - Experiment configurations
- `docs/` - Documentation
- `paper/` - Paper drafts

**Ignored (NOT committed):**
- `checkpoints/` - Model weights
- `data/` - Datasets
- `*.pth`, `*.pt`, `*.ckpt` - Weight files
- `wandb/`, `runs/` - Heavy logging

---

## Daily Workflow

### Phase 1: Local Development ($0)

```bash
# On your local machine
cd plantda-lite

# Write/edit code
# Test with tiny batch to catch errors
python src/train.py --debug --max_samples 10

# Commit and push
git add .
git commit -m "Add training scripts"
git push
```

### Phase 2: GPU Training (~$0.67/hr)

#### 2a. Rent GPU Instance
1. Go to [Vast.ai](https://vast.ai)
2. Select an instance matching these specs (in priority order):
   - **GPU: A100-SXM4-40GB** (NOT A100-PCIE) — SXM4 has higher memory bandwidth, ~4x faster training
   - **CPU cores: 32+** — our bottleneck is CPU-bound image transforms (resize, flip, rotate, normalize). More cores = more dataloader workers = GPU stays busy instead of waiting for data
   - **Price: ~$0.60-0.70/hr**
   - Disk speed matters less (we cache images in RAM)

   **Recommended instance:** A100 SXM4, 32+ CPU cores, 64+ GB RAM, ~$0.615/hr

   **Avoid:** A100-PCIE or instances with <16 CPU cores. On Day 3, an A100-PCIE with 16 CPU cores gave ~288s/epoch vs ~60s/epoch on A100-SXM4 with 32 cores.
3. Use PyTorch template image
4. Connect via SSH or web terminal

#### 2b. Setup Instance (First 10-15 min)

```bash
# Clone your repo
git clone https://github.com/imt08/plantda-lite /workspace
cd /workspace

# Configure Kaggle credentials BEFORE running setup.sh (required for dataset download)
# Option A: Copy from local machine (run from YOUR LOCAL MACHINE):
#   scp -P <PORT> ~/.kaggle/kaggle.json root@<IP>:~/.kaggle/kaggle.json
#
# Option B: Paste token manually on the server:
#   Get token from: kaggle.com -> Account -> API -> Create New Token
mkdir -p ~/.kaggle
echo '{"username":"YOUR_USERNAME","key":"YOUR_KAGGLE_KEY"}' > ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Run setup script (installs deps + downloads data)
chmod +x setup.sh
./setup.sh

# Verify setup
python -c "import torch; print(torch.cuda.is_available())"
ls data/plantvillage/
```

#### 2c. Run Training

```bash
# Train baseline models
python src/train.py --model mobilenetv3_small --epochs 50
python src/train.py --model ghostnet --epochs 50
python src/train.py --model shufflenetv2 --epochs 50

# Evaluate on PlantDoc (zero-shot)
python src/evaluate.py --checkpoint checkpoints/mobilenetv3_small_best.pth --dataset plantdoc
```

#### 2d. Save Progress Before Disconnecting

```bash
# 1. Push results to GitHub
git add results/
git commit -m "Day 1: baseline results"
git push

# 2. Upload checkpoints to Google Drive (using gdown/rclone)
# Option A: Using rclone (if configured)
rclone copy checkpoints/ gdrive:plantda-lite/checkpoints/

# Option B: Manual download to your PC
# Run this FROM YOUR LOCAL MACHINE:
scp -P <PORT> root@<IP>:/workspace/checkpoints/*.pth ./checkpoints/

# 3. Verify everything is saved
git status  # Should show nothing to commit
ls checkpoints/  # Note which files you need to backup
```

#### 2e. Destroy Instance
- Go to Vast.ai dashboard
- Click "Destroy" on your instance
- Confirm (this stops billing)

### Phase 3: Resume Next Day

```bash
# Rent new A100 instance
# Then run setup again:
git clone https://github.com/imt08/plantda-lite /workspace
cd /workspace
./setup.sh

# Download checkpoints from Google Drive (if needed)
# Option A: Using rclone
rclone copy gdrive:plantda-lite/checkpoints/ checkpoints/

# Option B: Using gdown (public link)
gdown --folder <GOOGLE_DRIVE_FOLDER_ID> -O checkpoints/

# Continue experiments
python src/train.py --model mobilenetv3_small_simam --epochs 50
```

---

## File Backup Checklist

### Before Destroying GPU Instance

- [ ] `git status` shows clean (all results committed)
- [ ] `git push` completed successfully
- [ ] Checkpoints backed up (Google Drive or local SCP)
- [ ] Training logs saved in `results/`
- [ ] Note down any running experiment status

### After Renting New Instance

- [ ] Cloned repo successfully
- [ ] Ran `setup.sh` without errors
- [ ] Datasets downloaded and extracted
- [ ] Previous checkpoints restored (if needed)
- [ ] GPU detected (`torch.cuda.is_available()`)

---

## Results Directory Structure

```
results/
├── baselines/
│   ├── mobilenetv3_small.json    # {train_acc, val_acc, plantdoc_acc, ...}
│   ├── ghostnet.json
│   └── shufflenetv2.json
├── ablations/
│   ├── simam.json
│   ├── randaugment.json
│   ├── cutmix.json
│   ├── background_aug.json
│   ├── mmd.json
│   └── full_model.json
├── training_logs/
│   ├── mobilenetv3_small_train.csv   # epoch, loss, acc per epoch
│   └── ...
└── figures/
    ├── training_curves.png
    ├── confusion_matrix.png
    └── gradcam/
        └── *.png
```

---

## Checkpoint Naming Convention

```
checkpoints/
├── mobilenetv3_small_best.pth        # Best validation accuracy
├── mobilenetv3_small_simam_best.pth  # With SimAM attention
├── ghostnet_best.pth
├── shufflenetv2_best.pth
└── full_model_best.pth               # Final model with all components
```

Each checkpoint contains:
```python
{
    'epoch': 35,
    'model_state_dict': ...,
    'optimizer_state_dict': ...,
    'val_acc': 0.9823,
    'config': {...}
}
```

---

## Cost Tracking

Keep a simple log to track GPU spending:

| Date | Duration | Task | Cost |
|------|----------|------|------|
| Mar 18 | ~4.5 hrs | Baselines + SimAM + BG seg | ~$3.00 |
| Mar 19 | ~3 hrs | Augmentation experiments | ~$2.00 |
| Mar 31 | ~3.5 hrs | MMD experiments + TTA + Grad-CAM | ~$2.50 |
| Apr 3 | ~2.5 hrs | Overlapping-class eval + transductive MMD | ~$2.50 |
| Apr 18 | ~1.5 hrs | LMMD attempts 1 & 2 (both failed) | ~$1.00 |
| Apr 19 | ~1.5 hrs | ResNet-50 + global MMD (Phase 2b) | ~$1.10 |
| **Total** | **~16.5 hrs** | | **~$12.10** |

---

## Evaluation Protocol Notes

See [evaluation_protocol_comparison.md](evaluation_protocol_comparison.md) for comprehensive comparison with literature.

### Key Protocol Differences from Literature

| Aspect | Our Protocol | MSUN / Standard UDA |
|--------|--------------|---------------------|
| Target data for DA | PD train split only | All target images |
| Test set | PD test split (held-out) | Same as DA images |
| Classes evaluated | All 27 PD classes | 20 overlapping classes |
| Dataset version | Original PlantDoc | Cropped PlantDoc |

### Evaluation Commands

```bash
# Standard evaluation (our protocol - stricter, 27 classes)
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth --dataset plantdoc

# 20-class evaluation (for MSUN comparison) - no retraining needed
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_best.pth --dataset plantdoc --overlapping_only

# Transductive training (MSUN-style) - requires retraining
python src/train.py --experiment shufflenetv2_simam_mmd_transductive
# Then evaluate on ALL PlantDoc (same images used for MMD)
python src/evaluate.py --checkpoint checkpoints/shufflenetv2_simam_mmd_transductive_best.pth --dataset plantdoc --pd_split all
```

**Reporting Strategy:** Report BOTH 27-class and 20-class results in the paper:
- **Primary (strict):** 27-class evaluation — shows real-world capability
- **Secondary (comparable):** 20-class evaluation — enables fair MSUN comparison

---

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size in config
- Use gradient accumulation

### "Module not found"
- Run `pip install -r requirements.txt` again
- Check you're in the right directory

### "Dataset not found"
- Re-run `./setup.sh`
- Check Kaggle credentials are set up

### "Git push rejected"
- Pull first: `git pull origin master`
- Then push again

### Lost checkpoint before backup
- Not critical for lightweight models
- Re-train takes ~1 hour
- Focus on saving results (metrics), not weights
