# Multi-Ellipse Detection Architecture

## 🎯 **Overview**

The multi-ellipse detection network is designed to handle cases where there are multiple ellipses in an image but only one is the target. This architecture can detect up to 3 ellipses per image and automatically rank them to find the correct one.

## 🏗️ **Architecture Components**

### **1. MultiEllipseNet**
- **Shared Backbone**: VGG16 with batch normalization
- **Classification Head**: Determines if image contains an ellipse (line vs ellipse)
- **Multi-Ellipse Regression Head**: Outputs parameters for up to 3 ellipses
- **Ranking Head**: Ranks the 3 ellipses by probability of being the "correct" one

### **2. MultiEllipseLitModule**
- PyTorch Lightning module for multi-ellipse detection
- Maintains the same interface as `EllipseLitModule` for compatibility
- Handles training with soft Dice loss for ranking
- Supports comprehensive metrics

## 🔧 **Key Features**

### **Multi-Ellipse Detection**
- Detects up to 3 ellipses per image (configurable)
- Each ellipse has 6 parameters: `[x, y, log(a), log(b), sin(2θ), cos(2θ)]`
- Coherent axis prediction ensuring `a >= b`

### **Ranking System**
- Ranking head outputs scores for each ellipse
- Soft Dice loss finds the best matching ellipse to ground truth
- Only gradients flow to the best matching ellipse
- Classification head learns from the selected ellipse

### **Interface Compatibility**
- Same forward interface as single ellipse model
- Internally selects best ellipse and outputs only that
- Works with existing evaluation pipelines
- Supports all comprehensive metrics

## 🚀 **Usage**

### **Training**

```bash
# Train multi-ellipse model
python3 ellipse_classifier/train.py \
  --train-manifest images/train_data.txt \
  --val-manifest images/val_data.txt \
  --model-type multi \
  --max-ellipses 3 \
  --lambda-ranking 0.5 \
  --batch 32 \
  --epochs 25 \
  --outdir runs/multi_ellipse
```

### **Key Parameters**
- `--model-type multi`: Use multi-ellipse architecture
- `--max-ellipses 3`: Maximum ellipses to detect
- `--lambda-ranking 0.5`: Weight for ranking loss

### **Evaluation**

```bash
# Evaluate multi-ellipse model (auto-detects model type)
python3 scripts/example_comprehensive_html_report.py
```

## 🧠 **Training Process**

### **1. Forward Pass**
1. Extract shared features using VGG16 backbone
2. Generate classification logits (line vs ellipse)
3. Generate parameters for 3 ellipses
4. Generate ranking scores for each ellipse

### **2. Best Ellipse Selection**
1. Create ground truth ellipse mask
2. Create predicted masks for all 3 ellipses
3. Compute soft Dice loss for each ellipse
4. Select ellipse with minimum Dice loss

### **3. Loss Computation**
- **Classification Loss**: Cross-entropy for line vs ellipse
- **Regression Loss**: Only on the best matching ellipse
- **Ranking Loss**: Cross-entropy to encourage correct ranking

### **4. Gradient Flow**
- Gradients only flow to the best matching ellipse
- Classification head learns from the selected ellipse
- Ranking head learns to predict the correct ellipse

## 📊 **Loss Functions**

### **Soft Dice Loss**
```python
def soft_dice_loss(pred_mask, target_mask, smooth=1e-6):
    intersection = (pred_mask * target_mask).sum(dim=(1, 2))
    union = pred_mask.sum(dim=(1, 2)) + target_mask.sum(dim=(1, 2))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()
```

### **Total Loss**
```
Total Loss = CE + λ_reg * Regression_Loss + λ_ranking * Ranking_Loss
```

Where:
- `CE`: Classification cross-entropy
- `λ_reg`: Regression loss weight (default: 1.0)
- `λ_ranking`: Ranking loss weight (default: 0.5)

## 🎨 **Network Architecture Details**

### **Shared Feature Extractor**
```python
self.shared = nn.Sequential(
    nn.Flatten(),
    nn.Linear(512 * 7 * 7, 1028),
    nn.ReLU(inplace=True),
    nn.Dropout(0.3),
)
```

### **Multi-Ellipse Regression Head**
```python
self.multi_reg_head = nn.Sequential(
    nn.Linear(1028, 512),
    nn.ReLU(inplace=True),
    nn.Dropout(0.2),
    nn.Linear(512, 256),
    nn.ReLU(inplace=True),
    nn.Dropout(0.2),
    nn.Linear(256, max_ellipses * 6)  # 6 parameters per ellipse
)
```

### **Ranking Head**
```python
self.ranking_head = nn.Sequential(
    nn.Linear(1028, 256),
    nn.ReLU(inplace=True),
    nn.Dropout(0.2),
    nn.Linear(256, max_ellipses)  # Outputs ranking scores
)
```

## 🔄 **Forward Pass Flow**

1. **Input**: Image tensor `[batch_size, 3, 224, 224]`
2. **Backbone**: VGG16 features `[batch_size, 512, 7, 7]`
3. **Shared**: Flattened features `[batch_size, 1028]`
4. **Classification**: Logits `[batch_size, 2]`
5. **Multi-Regression**: Ellipse params `[batch_size, 3, 6]`
6. **Ranking**: Scores `[batch_size, 3]`
7. **Selection**: Best ellipse `[batch_size, 6]`
8. **Output**: `(logits, best_ellipse)`

## 📈 **Advantages**

### **Handles Multiple Ellipses**
- Can detect up to 3 ellipses per image
- Automatically selects the correct one
- Learns underlying logic for ellipse selection

### **Robust Training**
- Soft Dice loss for robust ellipse matching
- Gradients only flow to relevant ellipse
- Ranking head learns selection criteria

### **Compatibility**
- Same interface as single ellipse model
- Works with existing evaluation pipelines
- Supports all comprehensive metrics

### **Flexibility**
- Configurable number of ellipses
- Adjustable ranking loss weight
- Same training phases and options

## 🎯 **Use Cases**

### **Multiple Ellipses in Image**
- Images with multiple ellipses but only one target
- Need to learn which ellipse is the "correct" one
- Underlying logic in data for ellipse selection

### **Robust Detection**
- Better handling of complex scenes
- Improved accuracy on challenging images
- Learns to ignore irrelevant ellipses

### **Research Applications**
- Study of ellipse selection criteria
- Analysis of multi-ellipse scenarios
- Comparison with single ellipse approach

## 🔧 **Configuration Options**

### **Model Parameters**
- `max_ellipses`: Maximum ellipses to detect (default: 3)
- `lambda_ranking`: Ranking loss weight (default: 0.5)
- `pretrained_backbone`: Use pretrained VGG16 (default: True)

### **Training Parameters**
- All standard training parameters from single ellipse model
- Additional `--lambda-ranking` parameter
- Same phase training and warmup options

### **Evaluation Parameters**
- Auto-detection of model type from checkpoint
- Same comprehensive metrics support
- Compatible with HTML report generation

## 📝 **Example Training Script**

```python
# scripts/example_multi_ellipse_training.py
cmd = [
    "python3", "ellipse_classifier/train.py",
    "--train-manifest", "images/train_data.txt",
    "--val-manifest", "images/val_data.txt",
    "--model-type", "multi",
    "--max-ellipses", "3",
    "--lambda-ranking", "0.5",
    "--batch", "32",
    "--epochs", "25",
    "--training-phase", "phase2",
    "--outdir", "runs/multi_ellipse"
]
```

## 🎉 **Summary**

The multi-ellipse detection architecture provides a powerful solution for handling complex images with multiple ellipses. It maintains full compatibility with the existing codebase while adding sophisticated ranking capabilities to automatically select the correct ellipse. The architecture is designed to learn the underlying logic in the data for ellipse selection, making it particularly useful for challenging real-world scenarios.