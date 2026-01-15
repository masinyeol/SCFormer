# SCFormer Implementation

## Overview
This repository contains the implementation of SCFormer, a deep learning model for EEG-based motor imagery classification. The implementation is built on top of the dpeeg framework and supports various datasets and evaluation strategies.

## 🚀 Quick Start - Minimal Working Example

### Environment Setup

#### 1. System Requirements
- Python 3.8+
- CUDA 11.0+ (optional, for GPU acceleration)

#### 2. Installation
```bash
# Clone the repository
git clone <repository-url>
cd SCFormer

# Create virtual environment (recommended)
python -m venv scformer_env
source scformer_env/bin/activate  # Linux/Mac
# or scformer_env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

#### 3. Verify Installation
```bash
python -c "import torch; print('PyTorch version:', torch.__version__)"
python -c "import dpeeg; print('dpeeg imported successfully')"
```

### 📊 Dataset Preparation

This project supports automatic dataset download. On first run, data will be automatically downloaded to the local cache directory.

Supported datasets:
- **BCICIV2A**: BCI Competition IV Dataset 2A (recommended for quick testing)
- **BCICIV2B**: BCI Competition IV Dataset 2B  
- **OpenBMI_MI**: OpenBMI Motor Imagery Dataset

### 🎯 Basic Training Examples

#### Example 1: Training SCFormer on BCICIV2A with Cross-Session Evaluation
```bash
# Basic usage - single subject training
python main.py --model SCFormer --dataset BCICIV2A --gpu 0 --subjects 1 --evaluate cross_session

# Multiple subjects training
python main.py --model SCFormer --dataset BCICIV2A --gpu 0 --subjects 1,2,3 --evaluate cross_session
```

#### Example 2: Different Evaluation Strategies
```bash
# Subject-dependent evaluation (train and test on same session)
python main.py --model SCFormer --dataset BCICIV2A --gpu 0 --subjects 1 --evaluate subject_dependent

# Leave-one-subject-out cross-validation (LOSO)
python main.py --model SCFormer --dataset BCICIV2A --gpu 0 --evaluate loso

# Cross-session evaluation (train on session 1, test on session 2)
python main.py --model SCFormer --dataset BCICIV2A --gpu 0 --subjects 1 --evaluate cross_session
```

#### Example 3: Custom Parameters
```bash
# Adjust training parameters
python main.py \
  --model SCFormer \
  --dataset BCICIV2A \
  --gpu 0 \
  --subjects 1 \
  --evaluate cross_session \
  --max_epochs_s1 500 \
  --no_increase_epochs 30 \
  --seed 42

# Add model-specific parameters
python main.py \
  --model SCFormer \
  --dataset BCICIV2A \
  --gpu 0 \
  --subjects 1 \
  --evaluate cross_session \
  --num_branches=4 \
  --nhead=8 \
  --layers=6
```

### 📈 Expected Output

After successful execution, you will see output similar to:

```
Final config: {'model': 'SCFormer', 'dataset': 'BCICIV2A', ...}
Downloading BCICIV2A dataset... (on first run)
Training started...
Epoch 1/1000: train_loss=1.234, valid_loss=1.345, valid_acc=0.456
...
Training completed!
Test Accuracy: 0.789
Results saved to: out/
```

### 🎨 Weights & Biases Integration

This project integrates W&B for experiment tracking:

```bash
# First-time login to W&B
wandb login

# Run experiment (will automatically create "BrainMI" project)
python main.py --model SCFormer --dataset BCICIV2A --gpu 0 --subjects 1 --evaluate cross_session
```

Visit [https://wandb.ai](https://wandb.ai) to view training progress and result visualizations.

## 📁 Project Structure
```
SCFormer/
├── configs/
│   ├── models/         # Model configuration files
│   │   ├── SCFormer.yaml
│   │   ├── EEGNet.yaml
│   │   └── ...
│   └── datasets/       # Dataset configuration files
│       ├── BCICIV2A.yaml
│       ├── BCICIV2B.yaml
│       └── OpenBMI_MI.yaml
├── dpeeg/             # Core framework code
│   ├── datasets/      # Dataset loaders
│   ├── models/        # Neural network models
│   ├── trainer/       # Training modules
│   ├── transforms/    # Data transformations
│   └── exps/          # Experiment strategies
├── main.py           # Main experiment script
├── requirements.txt  # Python dependencies
└── README.md        # This file
```

## ⚙️ Configuration Details

### Command Line Arguments
- `--model`: Model to use (default: "OursV6")
- `--dataset`: Dataset choice (options: ["BCICIV2A", "BCICIV2B", "OpenBMI_MI"])
- `--gpu`: GPU device ID (default: 2)
- `--seed`: Random seed (default: 42)
- `--subjects`: Subject list, comma-separated (default: [1])
- `--evaluate`: Evaluation strategy (options: ["subject_dependent", "cross_session", "loso"])
- `--max_epochs_s1`: Maximum epochs for stage 1 (default: 1000)
- `--no_increase_epochs`: Early stopping patience (default: 50)
- `--var_check`: Monitoring variable (default: "valid_loss")

### Model-Specific Parameters
You can pass model-specific parameters using the following format:
```bash
python main.py --model SCFormer --dataset BCICIV2A --num_branches=4 --nhead=8 --layers=6
```

### Supported Models
- SCFormer (main model of this project)
- EEGNet, EEGConformer, EEGDeformer
- FBCNet, CTNet, DeepConvNet
- Various other baseline models

## 📊 Evaluation Strategies

1. **Subject-dependent**: Training and testing within the same session
2. **Cross-session**: Training on session 1, testing on session 2
3. **LOSO**: Leave-one-subject-out cross-validation

## 🔧 Data Preprocessing

The implementation includes various preprocessing steps:
- Filter bank decomposition
- Z-score normalization
- Label mapping
- Time segmentation

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Errors**:
   ```bash
   # Run with CPU
   python main.py --model SCFormer --dataset BCICIV2A --gpu -1
   ```

2. **Out of Memory**:
   ```bash
   # Reduce batch size (in trainer) or use fewer subjects
   python main.py --model SCFormer --dataset BCICIV2A --subjects 1
   ```

3. **Dataset Download Failure**:
   - Check network connection
   - Ensure sufficient disk space
   - Manual cache cleanup: delete `~/.dpeeg/` directory

4. **W&B Connection Issues**:
   ```bash
   # Run in offline mode
   export WANDB_MODE=offline
   python main.py --model SCFormer --dataset BCICIV2A
   ```

### Environment Diagnostics
```bash
# Check Python version
python --version

# Check PyTorch installation
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# Check GPU
nvidia-smi  # if you have NVIDIA GPU
```

## 📚 Dependencies Explanation

Main dependencies include:
- `torch==2.4.1`: PyTorch deep learning framework
- `mne==1.9.0`: EEG signal processing
- `wandb==0.20.1`: Experiment tracking
- `numpy`, `pandas`, `scikit-learn`: Data processing
- `PyYAML`: Configuration file parsing

See `requirements.txt` for the complete dependency list.

## 🤝 Contributing

Issues and Pull Requests are welcome to improve this project!

## 📄 License

Please refer to the LICENSE file for details.
