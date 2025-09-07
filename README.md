# Ellipse Classifier

A deep learning system for detecting and localizing ellipses in images, built with PyTorch and PyTorch Lightning.

## 🚀 Quick Start

### Installation
```bash
pip install -e .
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
python ellipse_classifier/launch_dash_app.py
# Open http://localhost:8050
```

### HTML Report Generation
```bash
python ellipse_classifier/evaluate_models.py \
  --models runs/model1.ckpt:Model1 runs/model2.ckpt:Model2 \
  --manifest images/val_split.txt \
  --output comparison_report.html
```

## 📚 Documentation

- [Complete Documentation](docs/README.md) - Full project overview
- [Training Guide](docs/training_guide.md) - Detailed training instructions  
- [Evaluation Guide](docs/evaluation_guide.md) - Comprehensive evaluation methods
- [API Reference](docs/API.md) - Code documentation

## 📊 Data Format

Prepare a manifest CSV with columns:
- `filepath,label,cx,cy,a,b,theta_deg`
- `label` is 1 for ellipse, 0 for line. For lines, leave numeric cols empty.

## 🎯 Features

- **Classification**: Distinguish lines from ellipses
- **Regression**: Predict ellipse parameters (center, axes, angle)
- **Interactive Evaluation**: Web-based model comparison tool
- **Comprehensive Metrics**: Classification, regression, and shape metrics