# Evaluation Guide

This guide covers comprehensive evaluation methods for the ellipse classifier model.

## 🎯 Overview

The evaluation system provides multiple ways to assess model performance:
- **Command-line evaluation**: Quick metrics
- **Interactive Dash app**: Comprehensive analysis
- **HTML report generation**: Rich visualizations and comparisons
- **Programmatic evaluation**: Custom analysis scripts

## 🚀 Quick Evaluation

### Basic Command-Line Evaluation

```bash
ellipses-eval \
  --manifest data/splits/test.csv \
  --img-root data/raw \
  --ckpt experiments/runs/baseline/best.pt \
  --out eval_results.json
```

This outputs:
- Classification accuracy
- Results saved to JSON file

### Batch Evaluation

Evaluate multiple models:

```bash
# Evaluate baseline model
ellipses-eval --manifest data/splits/test.csv --img-root data/raw --ckpt experiments/runs/baseline/best.pt --out results_baseline.json

# Evaluate enhanced model
ellipses-eval --manifest data/splits/test.csv --img-root data/raw --ckpt experiments/runs/enhanced/best.pt --out results_enhanced.json
```

## 📄 HTML Report Generation

### Comprehensive Model Comparison

Generate rich HTML reports with detailed model comparisons:

```bash
python ellipse_classifier/evaluate_models.py \
  --models runs/model1.ckpt:Baseline runs/model2.ckpt:Enhanced \
  --manifest images/val_split.txt \
  --output model_comparison_report.html
```

**Features:**
- **Rich Visualizations**: Interactive charts and tables
- **Model Comparison**: Side-by-side performance metrics
- **Best Model Identification**: Automatic highlighting of top performers
- **Lightning Integration**: Uses PyTorch Lightning for evaluation
- **Export Ready**: Professional HTML reports for sharing

### HTML Report Features

- **Executive Summary**: Best models for each metric
- **Performance Tables**: Detailed comparison tables
- **Model Details**: Individual model analysis
- **Lightning Metrics**: PyTorch Lightning-specific metrics
- **Dataset Information**: Comprehensive dataset stats

## 📊 Interactive Evaluation (Dash App)

### Launching the App

```bash
python dash_evaluation_app.py
# Open http://localhost:8050
```

### Using the Interface

1. **Configure Dataset**
   - Set validation manifest path
   - Set image root directory
   - Configure batch size and image size

2. **Add Models**
   - Browse to model checkpoint files
   - Add custom descriptions
   - Manage multiple models

3. **Run Evaluation**
   - Click "Evaluate All" to run comprehensive evaluation
   - View results in interactive charts
   - Export data as CSV

### Features

- **Model Comparison**: Side-by-side performance metrics
- **Visual Charts**: Interactive performance visualizations
- **Data Export**: Download results and configurations
- **Categorized Analysis**: Performance by ellipse type

## 📈 Evaluation Metrics

### Classification Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **Accuracy** | Overall correct predictions | 0-1 |
| **Precision** | True positives / (True positives + False positives) | 0-1 |
| **Recall** | True positives / (True positives + False negatives) | 0-1 |
| **F1-Score** | Harmonic mean of precision and recall | 0-1 |
| **PR-AUC** | Area under precision-recall curve | 0-1 |

### Regression Metrics

| Metric | Description | Units |
|--------|-------------|-------|
| **Center Error** | Mean pixel distance from true center | pixels |
| **Axis Error A** | Relative error in semi-major axis | % |
| **Axis Error B** | Relative error in semi-minor axis | % |
| **Angle Error** | Mean absolute angle difference | degrees |

### Shape Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **IoU** | Intersection over Union | 0-1 |
| **Dice Coefficient** | 2 × Intersection / (Area1 + Area2) | 0-1 |
| **Chamfer Distance** | Point-to-point distance measure | pixels |

## 🔍 Detailed Analysis

### Programmatic Evaluation

```python
from ellipse_classifier.evaluate_models import EllipseEvaluator

# Initialize evaluator
evaluator = EllipseEvaluator(
    manifest_path="data/splits/test.csv",
    img_root="data/raw",
    batch_size=32,
    img_size=224
)

# Load model
evaluator.load_model("experiments/runs/baseline/best.pt", "Baseline Model")

# Run evaluation
results = evaluator.evaluate()

# Access specific metrics
print(f"Accuracy: {results['classification']['accuracy']:.3f}")
print(f"Center Error: {results['regression']['center_error']:.2f}px")
```

### Custom Analysis

```python
import torch
from ellipse_classifier.data import EllipseDataset
from ellipse_classifier.model import EllipseNet

# Load dataset
dataset = EllipseDataset("data/splits/test.csv", img_root="data/raw", train=False)

# Load model
model = EllipseNet(pretrained=False)
checkpoint = torch.load("experiments/runs/baseline/best.pt")
model.load_state_dict(checkpoint['state_dict'])
model.eval()

# Custom evaluation loop
with torch.no_grad():
    for batch in dataset:
        images, labels, targets, img_wh = batch
        predictions = model(images)
        # Your custom analysis here
```

## 📊 Performance Analysis

### Error Analysis

1. **Classification Errors**
   - False positives: Lines classified as ellipses
   - False negatives: Ellipses classified as lines
   - Analyze difficult cases

2. **Regression Errors**
   - Center localization errors
   - Axis length errors
   - Angle prediction errors

3. **Shape Analysis**
   - Elongated vs near-circular ellipses
   - Size-based performance
   - Orientation sensitivity

### Visualization

The Dash app provides:
- **Confusion matrices**: Classification performance
- **Error distributions**: Regression error histograms
- **Scatter plots**: Predicted vs actual values
- **Performance by category**: Grouped analysis

## 🎯 Model Comparison

### Comparing Multiple Models

```python
# Load multiple models
models = [
    ("baseline", "experiments/runs/baseline/best.pt"),
    ("enhanced", "experiments/runs/enhanced/best.pt"),
    ("tuned", "experiments/runs/tuned/best.pt")
]

# Evaluate all models
results = {}
for name, path in models:
    evaluator.load_model(path, name)
    results[name] = evaluator.evaluate()

# Compare results
for model_name, result in results.items():
    print(f"{model_name}: Accuracy={result['classification']['accuracy']:.3f}")
```

### Statistical Significance

For rigorous comparison:
1. **Cross-validation**: Multiple train/test splits
2. **Bootstrap sampling**: Confidence intervals
3. **Paired t-tests**: Statistical significance

## 📋 Evaluation Checklist

### Before Evaluation
- [ ] Test data is properly formatted
- [ ] Model checkpoint is valid
- [ ] Image paths are correct
- [ ] Evaluation environment is set up

### During Evaluation
- [ ] Monitor GPU memory usage
- [ ] Check for data loading errors
- [ ] Verify metric calculations
- [ ] Save intermediate results

### After Evaluation
- [ ] Review all metrics
- [ ] Analyze error cases
- [ ] Compare with baselines
- [ ] Document findings

## 🔧 Troubleshooting

### Common Issues

**Memory Errors**
```bash
# Reduce batch size
ellipses-eval --batch 16 --manifest data/splits/test.csv --ckpt model.pt
```

**Data Loading Issues**
- Check manifest CSV format
- Verify image file paths
- Ensure image files exist

**Model Loading Errors**
- Verify checkpoint file integrity
- Check model architecture compatibility
- Ensure proper device (CPU/GPU)

### Debug Mode

Enable verbose output:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Your evaluation code here
```

## 📈 Performance Benchmarks

### Expected Performance

| Dataset Size | Training Time | Evaluation Time |
|--------------|---------------|-----------------|
| 1K images | ~5 minutes | ~30 seconds |
| 10K images | ~30 minutes | ~3 minutes |
| 100K images | ~3 hours | ~30 minutes |

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | GTX 1060 | RTX 3080+ |
| RAM | 8GB | 16GB+ |
| Storage | SSD | NVMe SSD |

## 📝 Reporting Results

### Standard Report Format

```markdown
## Model Evaluation Report

### Model Information
- **Name**: baseline_v1
- **Checkpoint**: experiments/runs/baseline/best.pt
- **Training Data**: 10,002 samples
- **Test Data**: 1,002 samples

### Performance Metrics
- **Accuracy**: 0.923
- **Precision**: 0.915
- **Recall**: 0.931
- **F1-Score**: 0.923

### Regression Performance
- **Center Error**: 2.3px
- **Axis Error A**: 8.5%
- **Axis Error B**: 9.2%
- **Angle Error**: 12.4°

### Analysis
- Model performs well on standard ellipses
- Struggles with very elongated shapes
- Good generalization to unseen data
```

## 🚀 Next Steps

After evaluation:
1. **Analyze** error patterns and difficult cases
2. **Iterate** on model architecture or training
3. **Optimize** hyperparameters based on results
4. **Deploy** best-performing model