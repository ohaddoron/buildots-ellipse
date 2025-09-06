#!/usr/bin/env python3
"""
Example script showing how to use the evaluation pipeline.
"""

import subprocess
import sys
from pathlib import Path

def run_evaluation():
    """Example of how to run the evaluation pipeline."""
    
    # Example model configurations
    models = [
        "runs/experiment_1/checkpoints/best.ckpt:Baseline Model (Phase 1 only)",
        "runs/experiment_2/checkpoints/best.ckpt:Phase 2 with Angle Warmup",
        "runs/experiment_3/checkpoints/best.ckpt:With Gradient Cleaning",
        "runs/experiment_4/checkpoints/best.ckpt:Coherent Axis Prediction"
    ]
    
    # Check which model files actually exist
    existing_models = []
    for model_spec in models:
        model_path = model_spec.split(':')[0]
        if Path(model_path).exists():
            existing_models.append(model_spec)
        else:
            print(f"Model not found: {model_path}")
    
    if not existing_models:
        print("No model files found. Please check your model paths.")
        return
    
    # Run evaluation
    cmd = [
        sys.executable, "evaluate_models.py",
        "--models"] + existing_models + [
        "--val-manifest", "val_split.txt",  # Use your validation split
        "--output", "model_comparison_report.html",
        "--batch-size", "32",
        "--img-size", "64"
    ]
    
    print("Running evaluation pipeline...")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("Evaluation completed successfully!")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Evaluation failed: {e}")
        print(f"Error output: {e.stderr}")

if __name__ == "__main__":
    run_evaluation()