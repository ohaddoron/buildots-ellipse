#!/usr/bin/env python3
"""
Example script showing how to use the Lightning-based evaluation pipeline with HTML reports.
"""

import subprocess
import sys
from pathlib import Path

def run_evaluation():
    """Example of how to run the Lightning-based evaluation pipeline."""
    
    # Example model configurations (adjust paths as needed)
    models = [
        "runs/baseline/lightning_logs/version_0/best.ckpt:Baseline Model",
        "runs/canny/lightning_logs/version_0/best.ckpt:Canny",
        "runs/sobel/lightning_logs/version_0/best.ckpt:Sobel",
        "runs/adaptive_cleaning/lightning_logs/version_0/best.ckpt:Adaptive"
    ]
    
    # Check which model files actually exist
    existing_models = []
    for model_spec in models:
        model_path = model_spec.split(':')[0]
        if Path(model_path).exists():
            existing_models.append(model_spec)
        else:
            print(f"⚠️  Model not found: {model_path}")
    
    if not existing_models:
        print("❌ No model files found. Please check your model paths.")
        print("💡 Make sure you have trained models in the runs/ directory")
        return
    
    print(f"✅ Found {len(existing_models)} models to evaluate")
    
    # Run evaluation with HTML report generation
    cmd = [
        sys.executable, "ellipse_classifier/evaluate_models.py",
        "--models"] + existing_models + [
        "--manifest", "images/val_split.txt",  # Adjust path as needed
        "--img-root", "images",                # Adjust path as needed
        "--output", "model_comparison_report.html",
        "--batch-size", "32",
        "--img-size", "224",
        "--num-workers", "4"
    ]
    
    print("🚀 Running Lightning-based evaluation pipeline...")
    print(f"📋 Command: {' '.join(cmd)}")
    print("⚡ Using PyTorch Lightning for evaluation")
    print("📄 Will generate HTML report with rich visualizations")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Evaluation completed successfully!")
        print(result.stdout)
        
        # Check if HTML report was generated
        if Path("model_comparison_report.html").exists():
            print(f"\n📄 HTML report generated: model_comparison_report.html")
            print("🌐 Open the HTML file in your browser to view the results")
        else:
            print("⚠️  HTML report not found - check for errors")
            
    except subprocess.CalledProcessError as e:
        print(f"❌ Evaluation failed: {e}")
        print(f"📋 Error output: {e.stderr}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    run_evaluation()