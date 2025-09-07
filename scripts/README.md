# Scripts Directory

This directory contains utility scripts for the ellipse classifier project.

## 📊 **Evaluation Scripts**

### `example_comprehensive_html_report.py`
**Main script for generating comprehensive HTML reports**
- Generates beautiful HTML reports with highlighted metrics
- Includes classification, regression, shape overlap, and contour geometry metrics
- Best model highlighting with color-coded sections
- Professional styling with responsive design

**Usage:**
```bash
python3 scripts/example_comprehensive_html_report.py
```

### `example_comprehensive_evaluation.py`
**Comprehensive evaluation using LightningEllipseEvaluator**
- Demonstrates the comprehensive evaluation pipeline
- Uses the LightningEllipseEvaluator class
- Includes all advanced metrics (shape overlap, contour geometry)
- Saves results to JSON files

**Usage:**
```bash
python3 scripts/example_comprehensive_evaluation.py
```

### `example_lightning_comprehensive_evaluation.py`
**Comprehensive evaluation using Lightning's test step**
- Uses PyTorch Lightning's built-in test functionality
- Comprehensive metrics integrated directly into the model
- Demonstrates how to retrieve metrics from the model itself
- No external evaluator needed

**Usage:**
```bash
python3 scripts/example_lightning_comprehensive_evaluation.py
```

### `example_evaluation.py`
**Basic evaluation example**
- Simple example of running the evaluation pipeline
- Shows how to check for existing model files
- Demonstrates basic usage patterns

**Usage:**
```bash
python3 scripts/example_evaluation.py
```

### `example_multi_ellipse_training.py`
**Multi-ellipse training example**
- Demonstrates training the new multi-ellipse model
- Shows configuration for detecting up to 3 ellipses
- Includes ranking loss and soft Dice loss setup
- Maintains same interface as single ellipse model

**Usage:**
```bash
python3 scripts/example_multi_ellipse_training.py
```

## 🛠️ **Utility Scripts**

### `prepare_manifest.py`
**Data preparation utility**
- Converts image directories to manifest files
- Creates train/validation/test splits
- Handles different data formats

**Usage:**
```bash
python3 scripts/prepare_manifest.py --help
```

### `create_train_val_split.py`
**Dataset splitting utility**
- Creates train/validation splits from a dataset
- Handles different splitting strategies
- Maintains class balance

**Usage:**
```bash
python3 scripts/create_train_val_split.py --help
```

## 🚀 **Quick Start**

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train a model:**
   ```bash
   # Single ellipse model
   python3 ellipse_classifier/train.py --train-manifest images/train.txt --val-manifest images/val.txt
   
   # Multi-ellipse model
   python3 ellipse_classifier/train.py --train-manifest images/train.txt --val-manifest images/val.txt --model-type multi
   ```

3. **Run comprehensive HTML report:**
   ```bash
   python3 scripts/example_comprehensive_html_report.py
   ```

4. **View the generated report:**
   - Open `comprehensive_evaluation_report.html` in your browser

## 📋 **Requirements**

All scripts require:
- Model checkpoints in `runs/` directory
- Test manifest file (e.g., `images/test_data.txt`)
- Images in the `images/` directory
- All dependencies from `requirements.txt`

## 🎯 **Script Features**

### HTML Report Features:
- 🏆 Best model highlighting with green badges
- 📊 Color-coded metric sections
- 🎯 Classification metrics (green theme)
- 📐 Regression metrics (orange theme)
- 🔲 Shape overlap metrics (purple theme)
- 📏 Contour geometry metrics (red theme)
- 🎨 Modern responsive design
- 📈 Interactive elements

### Comprehensive Metrics:
- **Classification**: Accuracy, balanced accuracy, precision, recall, F1, PR-AUC
- **Regression**: Center error, axes error, angle error (with special handling for near-circles)
- **Shape Overlap**: Mask IoU/Dice between GT and predicted ellipse masks
- **Contour Geometry**: Bidirectional Chamfer distance between contours

## 🔧 **Configuration**

All scripts can be customized by editing the configuration variables at the top of each file:
- Model checkpoint paths
- Manifest file paths
- Image root directories
- Batch sizes and other parameters
- Enable/disable expensive shape metrics