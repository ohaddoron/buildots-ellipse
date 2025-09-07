# Training Guide

This guide covers everything you need to know about training the ellipse classifier model.

## 📋 Prerequisites

1. **Data Preparation**: Ensure you have your manifest CSV files ready
2. **Environment Setup**: Install dependencies with `pip install -e .`
3. **GPU Access**: Training is much faster with CUDA-enabled GPU

## 🗂️ Data Organization

### Required Directory Structure

```
data/
├── raw/
│   └── images/
│       ├── train/
│       └── test/
├── processed/
│   ├── train_data.txt
│   ├── val_split.txt
│   └── test_data.txt
└── splits/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

### Manifest CSV Format

Your training manifest should follow this format:

```csv
filepath,label,cx,cy,a,b,theta_deg
data/raw/images/train/0001.jpg,1,34,32,16,17,25
data/raw/images/train/0002.jpg,0,0,0,0,0,0
```

- **filepath**: Relative path to image from project root
- **label**: 1 for ellipse, 0 for line
- **cx, cy**: Center coordinates (pixels)
- **a, b**: Semi-major and semi-minor axes (pixels)
- **theta_deg**: Rotation angle in degrees

## 🚀 Basic Training

### Simple Training Command

```bash
ellipses-train \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/baseline
```

### Training with Custom Parameters

```bash
ellipses-train \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/experiment_1 \
  --batch 32 \
  --epochs 50 \
  --lr 1e-4 \
  --img-size 256 \
  --lambda-reg 2.0
```

## ⚙️ Advanced Training Options

### Circle Filtering

Filter out near-circular ellipses to focus on elongated shapes:

```bash
ellipses-train \
  --exclude-circles \
  --circle-threshold 0.9 \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/no_circles
```

### Gradient Cleaning

Apply edge enhancement to highlight ellipse boundaries:

```bash
ellipses-train \
  --use-gradient-cleaning \
  --gradient-cleaning-method canny \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/edge_enhanced
```

### Loss Function Tuning

Fine-tune loss weights for your specific use case:

```bash
ellipses-train \
  --w-center 2.0 \
  --w-axes 1.5 \
  --w-angle 0.5 \
  --lambda-reg 1.5 \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/tuned_loss
```

## 📊 Monitoring Training

### TensorBoard

View training progress in real-time:

```bash
tensorboard --logdir experiments/runs
```

Key metrics to monitor:
- **Loss curves**: Total, classification, and regression losses
- **Accuracy**: Training and validation accuracy
- **Regression metrics**: Center error, axis errors, angle error

### Training Output

The training script outputs:
- **Checkpoints**: `best.pt` (best validation loss), `last.pt` (final epoch)
- **Logs**: TensorBoard logs in the output directory
- **Hyperparameters**: Saved in `hparams.yaml`

## 🔄 Training Phases

The model supports two-phase training:

### Phase 1: Classification Focus
- Emphasizes classification accuracy
- Lighter regression loss weight
- Good for initial convergence

### Phase 2: Regression Focus
- Increases regression loss weight
- Fine-tunes ellipse parameters
- Better for precise localization

## 🎯 Best Practices

### Data Quality
1. **Balanced Dataset**: Ensure good mix of lines and ellipses
2. **Quality Annotations**: Accurate ellipse parameters are crucial
3. **Data Augmentation**: Built-in transforms help with generalization

### Hyperparameter Tuning
1. **Learning Rate**: Start with 3e-4, adjust based on convergence
2. **Batch Size**: Larger batches (64+) for stable training
3. **Image Size**: 224px works well, 256px for higher resolution

### Training Strategy
1. **Early Stopping**: Prevents overfitting
2. **Learning Rate Scheduling**: Cosine annealing for smooth convergence
3. **Regularization**: Dropout and weight decay prevent overfitting

## 🐛 Troubleshooting

### Common Issues

**Training Loss Not Decreasing**
- Check learning rate (try 1e-4)
- Verify data loading (check manifest format)
- Ensure GPU is being used

**Validation Accuracy Plateaus**
- Increase model capacity
- Add data augmentation
- Check for data leakage

**Memory Issues**
- Reduce batch size
- Decrease image size
- Use gradient accumulation

### Debug Mode

Enable detailed logging:

```bash
ellipses-train \
  --train-manifest data/splits/train.csv \
  --val-manifest data/splits/val.csv \
  --img-root data/raw \
  --outdir experiments/runs/debug \
  --batch 16 \
  --epochs 5
```

## 📈 Performance Optimization

### GPU Utilization
- Use mixed precision training (automatic with PyTorch Lightning)
- Optimize data loading with multiple workers
- Use larger batch sizes when memory allows

### Training Speed
- Pre-process images to consistent size
- Use SSD storage for faster I/O
- Consider data caching for small datasets

## 🔄 Experiment Management

### Naming Conventions
- `baseline`: Standard configuration
- `no_circles`: Circle filtering enabled
- `edge_enhanced`: Gradient cleaning enabled
- `tuned_loss`: Custom loss weights

### Configuration Files
Save experiment configs in `experiments/configs/`:

```yaml
# experiments/configs/baseline.yaml
batch_size: 64
epochs: 25
learning_rate: 3e-4
img_size: 224
lambda_reg: 1.0
```

## 📝 Next Steps

After training:
1. **Evaluate** your model with `ellipses-eval`
2. **Compare** models using the Dash app
3. **Analyze** results in TensorBoard
4. **Iterate** based on performance metrics