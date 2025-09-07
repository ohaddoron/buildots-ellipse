# Ellipse Classifier

A deep learning system for detecting and localizing ellipses in images, built with PyTorch and PyTorch Lightning.

## 🎯 Overview

This project provides a complete pipeline for:
- **Classification**: Distinguishing between lines and ellipses
- **Regression**: Predicting ellipse parameters (center, axes, angle)
- **Evaluation**: Comprehensive metrics and interactive visualization

## 📁 Project Structure

```
ellipse-classifier/
├── ellipse_classifier/          # Main package
│   ├── model.py                 # EllipseNet neural network
│   ├── model_lightning.py       # PyTorch Lightning wrapper
│   ├── data.py                  # Dataset and data loading
│   ├── losses.py                # Custom loss functions
│   ├── metrics.py               # Evaluation metrics
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation script
│   └── ...
├── data/                        # Data organization
│   ├── raw/                     # Original images
│   ├── processed/               # Processed manifests
│   └── splits/                  # Train/val/test splits
├── experiments/                 # Experiment tracking
│   ├── runs/                    # Training runs
│   └── configs/                 # Configuration files
├── notebooks/                   # Jupyter notebooks
├── scripts/                     # Utility scripts
├── docs/                        # Documentation
└── apps/                        # Applications (Dash app)
```

## 🚀 Quick Start

### Installation

```bash
# Install in editable mode
pip install -e .

# Or install dependencies manually
pip install -r requirements.txt
```

### Training

```bash
ellipses-train \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/exp1
```

### Evaluation

```bash
ellipses-eval \
  --manifest data/splits/test.csv \
  --img-root data/raw \
  --ckpt experiments/runs/exp1/best.pt
```

### Interactive Evaluation

```bash
python dash_evaluation_app.py
# Open http://localhost:8050
```

## 📊 Data Format

### Manifest CSV Format

Each row in your manifest CSV should have these columns:

| Column | Description | Example |
|--------|-------------|---------|
| `filepath` | Path to image file | `data/raw/images/train/0001.jpg` |
| `label` | 1 for ellipse, 0 for line | `1` |
| `cx` | Center X coordinate | `34` |
| `cy` | Center Y coordinate | `32` |
| `a` | Semi-major axis | `16` |
| `b` | Semi-minor axis | `17` |
| `theta_deg` | Rotation angle (degrees) | `25` |

**Note**: For lines (label=0), leave numeric columns empty or set to 0.

## 🧠 Model Architecture

The `EllipseNet` model uses:
- **Backbone**: VGG16 with batch normalization
- **Classification Head**: 2-class classifier (line vs ellipse)
- **Regression Head**: 6-parameter ellipse predictor (cx, cy, a, b, theta, confidence)

## 📈 Evaluation Metrics

### Classification Metrics
- Accuracy, Precision, Recall, F1-Score
- Precision-Recall AUC

### Regression Metrics
- Center pixel error
- Axis relative errors
- Angle error (degrees)

### Shape Metrics
- IoU (Intersection over Union)
- Dice coefficient
- Chamfer distance

## 🔧 Configuration

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--batch` | 64 | Batch size |
| `--epochs` | 25 | Number of epochs |
| `--lr` | 3e-4 | Learning rate |
| `--img-size` | 224 | Input image size |
| `--lambda-reg` | 1.0 | Regression loss weight |

### Advanced Options

- `--exclude-circles`: Filter near-circular ellipses
- `--use-gradient-cleaning`: Apply edge enhancement
- `--pretrained-backbone`: Use ImageNet pretrained weights

## 📚 Documentation

- [Training Guide](training_guide.md) - Detailed training instructions
- [Evaluation Guide](evaluation_guide.md) - Comprehensive evaluation methods
- [API Reference](API.md) - Code documentation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.