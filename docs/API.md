# API Reference

This document provides detailed API documentation for the ellipse classifier package.

## 📦 Package Overview

```python
import ellipse_classifier
```

## 🧠 Model Classes

### EllipseNet

The main neural network for ellipse detection.

```python
from ellipse_classifier.model import EllipseNet

model = EllipseNet(pretrained=True)
```

**Parameters:**
- `pretrained` (bool): Whether to use ImageNet pretrained weights

**Methods:**
- `forward(x)`: Forward pass through the network
  - Input: `x` (torch.Tensor) - Batch of images
  - Output: `(logits, reg_params)` - Classification logits and regression parameters

### EllipseLitModule

PyTorch Lightning wrapper for training and evaluation.

```python
from ellipse_classifier.model_lightning import EllipseLitModule

module = EllipseLitModule(
    lr=3e-4,
    weight_decay=1e-4,
    lambda_reg=1.0
)
```

**Key Parameters:**
- `lr` (float): Learning rate
- `weight_decay` (float): Weight decay for regularization
- `lambda_reg` (float): Regression loss weight
- `w_center` (float): Center loss weight
- `w_axes` (float): Axes loss weight
- `w_angle` (float): Angle loss weight

## 📊 Data Classes

### EllipseDataset

Dataset class for loading ellipse data.

```python
from ellipse_classifier.data import EllipseDataset

dataset = EllipseDataset(
    manifest_path="data/splits/train.csv",
    img_root="data/raw",
    train=True,
    img_size=224
)
```

**Parameters:**
- `manifest_path` (str): Path to CSV manifest file
- `img_root` (str): Root directory for images
- `train` (bool): Whether dataset is for training
- `img_size` (int): Target image size

**Methods:**
- `__len__()`: Returns dataset size
- `__getitem__(idx)`: Returns sample at index

## 🎯 Loss Functions

### total_loss

Combined classification and regression loss.

```python
from ellipse_classifier.losses import total_loss

loss = total_loss(
    logits=logits,
    reg_params=reg_params,
    target_cls=target_cls,
    target_reg=target_reg,
    mask=mask,
    lambda_reg=1.0
)
```

**Parameters:**
- `logits` (torch.Tensor): Classification predictions
- `reg_params` (torch.Tensor): Regression predictions
- `target_cls` (torch.Tensor): Classification targets
- `target_reg` (torch.Tensor): Regression targets
- `mask` (torch.Tensor): Valid sample mask
- `lambda_reg` (float): Regression loss weight

### regression_loss

Regression loss for ellipse parameters.

```python
from ellipse_classifier.losses import regression_loss

loss = regression_loss(
    pred=pred,
    target=target,
    mask=mask,
    w_center=1.0,
    w_axes=1.0,
    w_angle=0.5
)
```

## 📏 Metrics

### Classification Metrics

```python
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

accuracy = MulticlassAccuracy(num_classes=2)
f1_score = MulticlassF1Score(num_classes=2, average="macro")
```

### Regression Metrics

```python
from ellipse_classifier.metrics import angle_mae_deg, center_px_error

angle_error = angle_mae_deg(pred_angles, target_angles)
center_error = center_px_error(pred_centers, target_centers)
```

## 🔧 Utility Functions

### Model Loading

```python
from ellipse_classifier.utils import load_ckpt

load_ckpt(checkpoint_path, model, optimizer=None)
```

### Data Saving

```python
from ellipse_classifier.utils import save_json

save_json(filepath, data)
```

## 🚀 Training Script

### Command Line Interface

```bash
ellipses-train [OPTIONS]
```

**Required Arguments:**
- `--train-manifest`: Path to training manifest
- `--val-manifest`: Path to validation manifest

**Optional Arguments:**
- `--img-root`: Root directory for images
- `--batch`: Batch size (default: 64)
- `--epochs`: Number of epochs (default: 25)
- `--lr`: Learning rate (default: 3e-4)
- `--outdir`: Output directory (default: "runs")
- `--img-size`: Image size (default: 224)

**Advanced Options:**
- `--exclude-circles`: Filter near-circular ellipses
- `--use-gradient-cleaning`: Apply edge enhancement
- `--lambda-reg`: Regression loss weight
- `--w-center`: Center loss weight
- `--w-axes`: Axes loss weight
- `--w-angle`: Angle loss weight

### Programmatic Training

```python
from ellipse_classifier.train import main
import sys

# Set up arguments
sys.argv = [
    "train.py",
    "--train-manifest", "data/splits/train.csv",
    "--val-manifest", "data/splits/val.csv",
    "--img-root", "data/raw",
    "--outdir", "experiments/runs/exp1"
]

main()
```

## 🔍 Evaluation Script

### Command Line Interface

```bash
ellipses-eval [OPTIONS]
```

**Required Arguments:**
- `--manifest`: Path to test manifest
- `--ckpt`: Path to model checkpoint

**Optional Arguments:**
- `--img-root`: Root directory for images
- `--batch`: Batch size (default: 128)
- `--device`: Device to use (default: auto)
- `--out`: Output file (default: "eval.json")

### Programmatic Evaluation

```python
from ellipse_classifier.evaluate import main
import sys

# Set up arguments
sys.argv = [
    "evaluate.py",
    "--manifest", "data/splits/test.csv",
    "--ckpt", "experiments/runs/baseline/best.pt",
    "--img-root", "data/raw"
]

main()
```

## 📊 Advanced Evaluation

### EllipseEvaluator

Comprehensive evaluation framework.

```python
from ellipse_classifier.evaluate_models import EllipseEvaluator

evaluator = EllipseEvaluator(
    manifest_path="data/splits/test.csv",
    img_root="data/raw",
    batch_size=32,
    img_size=224,
    num_workers=4
)

# Load model
evaluator.load_model("experiments/runs/baseline/best.pt", "Baseline")

# Run evaluation
results = evaluator.evaluate()

# Access results
accuracy = results['classification']['accuracy']
center_error = results['regression']['center_error']
```

**Methods:**
- `load_model(checkpoint_path, description)`: Load model for evaluation
- `evaluate()`: Run comprehensive evaluation
- `get_predictions()`: Get model predictions
- `compute_metrics()`: Compute all metrics

## 🎨 Data Transforms

### Available Transforms

```python
from ellipse_classifier.transforms import get_transforms

train_transforms, val_transforms = get_transforms(img_size=224)
```

**Training Transforms:**
- Random horizontal flip
- Random rotation
- Color jitter
- Normalization

**Validation Transforms:**
- Resize
- Normalization

## 📁 Data Format

### Manifest CSV Format

```csv
filepath,label,cx,cy,a,b,theta_deg
data/raw/images/train/0001.jpg,1,34,32,16,17,25
data/raw/images/train/0002.jpg,0,0,0,0,0,0
```

**Columns:**
- `filepath`: Path to image file
- `label`: 1 for ellipse, 0 for line
- `cx`: Center X coordinate
- `cy`: Center Y coordinate
- `a`: Semi-major axis
- `b`: Semi-minor axis
- `theta_deg`: Rotation angle in degrees

## 🔧 Configuration

### Hyperparameter Configuration

```python
# Default configuration
config = {
    "batch_size": 64,
    "epochs": 25,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "img_size": 224,
    "lambda_reg": 1.0,
    "w_center": 1.0,
    "w_axes": 1.0,
    "w_angle": 0.5
}
```

### Model Configuration

```python
# Model architecture
model_config = {
    "backbone": "vgg16_bn",
    "pretrained": True,
    "num_classes": 2,
    "regression_params": 6
}
```

## 🐛 Error Handling

### Common Exceptions

```python
# File not found
FileNotFoundError: "Manifest file not found"

# Invalid data format
ValueError: "Invalid manifest format"

# Model loading error
RuntimeError: "Failed to load checkpoint"
```

### Debugging Tips

1. **Check data paths**: Ensure all file paths are correct
2. **Verify data format**: Check manifest CSV format
3. **Monitor memory**: Watch GPU memory usage
4. **Enable logging**: Use debug mode for detailed output

## 📚 Examples

### Complete Training Pipeline

```python
import torch
from torch.utils.data import DataLoader
from ellipse_classifier.data import EllipseDataset
from ellipse_classifier.model_lightning import EllipseLitModule
import pytorch_lightning as pl

# Load data
train_dataset = EllipseDataset("data/splits/train.csv", img_root="data/raw", train=True)
val_dataset = EllipseDataset("data/splits/val.csv", img_root="data/raw", train=False)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# Initialize model
model = EllipseLitModule(lr=3e-4, lambda_reg=1.0)

# Train
trainer = pl.Trainer(max_epochs=25, gpus=1)
trainer.fit(model, train_loader, val_loader)
```

### Custom Evaluation

```python
import torch
from ellipse_classifier.model import EllipseNet
from ellipse_classifier.data import EllipseDataset

# Load model
model = EllipseNet(pretrained=False)
checkpoint = torch.load("experiments/runs/baseline/best.pt")
model.load_state_dict(checkpoint['state_dict'])
model.eval()

# Load data
dataset = EllipseDataset("data/splits/test.csv", img_root="data/raw", train=False)

# Evaluate
correct = 0
total = 0
with torch.no_grad():
    for batch in dataset:
        images, labels, targets, img_wh = batch
        logits, reg_params = model(images)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total
print(f"Accuracy: {accuracy:.3f}")
```