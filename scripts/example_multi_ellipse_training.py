#!/usr/bin/env python3
"""
Example script demonstrating multi-ellipse training.

This script shows how to train the new multi-ellipse model that can:
- Detect up to 3 ellipses per image
- Rank ellipses to find the correct one
- Use soft Dice loss for ranking
- Maintain the same interface as the single ellipse model
"""

import subprocess
import sys
from pathlib import Path

def main():
    """Example of training the multi-ellipse model."""
    
    print("🚀 Multi-Ellipse Training Example")
    print("=" * 50)
    
    # Example training command for multi-ellipse model
    cmd = [
        "python3", "ellipse_classifier/train.py",
        "--train-manifest", "images/train_data.txt",  # Adjust path as needed
        "--val-manifest", "images/val_data.txt",      # Adjust path as needed
        "--img-root", "images",                       # Adjust path as needed
        "--model-type", "multi",                      # Use multi-ellipse model
        "--max-ellipses", "3",                        # Detect up to 3 ellipses
        "--lambda-ranking", "0.5",                    # Ranking loss weight
        "--batch", "32",
        "--epochs", "25",
        "--lr", "3e-4",
        "--outdir", "runs/multi_ellipse",
        "--img-size", "224",
        "--pretrained-backbone",                       # Use pretrained VGG16
        "--training-phase", "phase2",                 # Include angle training
        "--angle-warmup-epochs", "5",                 # Warmup angle loss
        "--circularity-weight",                        # Enable circularity weighting
        "--early-stopping",                           # Enable early stopping
        "--early-stopping-patience", "10"
    ]
    
    print("📋 Training Configuration:")
    print(f"   Model Type: Multi-ellipse (up to 3 ellipses)")
    print(f"   Ranking Loss Weight: 0.5")
    print(f"   Training Phase: phase2 (with angle)")
    print(f"   Angle Warmup Epochs: 5")
    print(f"   Batch Size: 32")
    print(f"   Learning Rate: 3e-4")
    print(f"   Output Directory: runs/multi_ellipse")
    print()
    
    print("🎯 Multi-Ellipse Model Features:")
    print("   ✅ Detects up to 3 ellipses per image")
    print("   ✅ Ranks ellipses using soft Dice loss")
    print("   ✅ Selects best ellipse automatically")
    print("   ✅ Same interface as single ellipse model")
    print("   ✅ Comprehensive metrics support")
    print("   ✅ PyTorch Lightning integration")
    print()
    
    print("🔧 Key Parameters:")
    print("   --model-type multi: Use multi-ellipse architecture")
    print("   --max-ellipses 3: Maximum ellipses to detect")
    print("   --lambda-ranking 0.5: Weight for ranking loss")
    print("   --training-phase phase2: Include angle training")
    print()
    
    # Uncomment the following lines to actually run the training
    # print("🚀 Starting multi-ellipse training...")
    # try:
    #     subprocess.run(cmd, check=True)
    #     print("✅ Multi-ellipse training completed successfully!")
    # except subprocess.CalledProcessError as e:
    #     print(f"❌ Training failed: {e}")
    # except FileNotFoundError:
    #     print("❌ Error: python3 command not found or script path is incorrect.")
    
    print("💡 To run the training:")
    print("   1. Ensure you have training data in the correct paths")
    print("   2. Uncomment the training execution code above")
    print("   3. Run this script: python3 scripts/example_multi_ellipse_training.py")
    print()
    
    print("📊 After training, you can evaluate with:")
    print("   python3 scripts/example_comprehensive_html_report.py")
    print("   (The evaluator will auto-detect the model type)")

if __name__ == "__main__":
    main()