#!/usr/bin/env python3
"""
Create stratified train/validation split from train_data.txt
"""

import os
import random
from collections import defaultdict

def create_stratified_split(input_file, train_output, val_output, val_ratio=0.2, random_state=42):
    """
    Create stratified train/validation split from the input file.
    
    Args:
        input_file: Path to the input data file
        train_output: Path to write training split
        val_output: Path to write validation split
        val_ratio: Ratio of data to use for validation (default: 0.2)
        random_state: Random seed for reproducibility
    """
    
    # Set random seed for reproducibility
    random.seed(random_state)
    
    # Read all lines from the input file
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    # Skip the header line
    header = lines[0]
    data_lines = lines[1:]
    
    # Group lines by label (ellipse vs non-ellipse)
    ellipse_lines = []
    non_ellipse_lines = []
    
    for line in data_lines:
        if line.strip():  # Skip empty lines
            parts = line.strip().split()
            if len(parts) >= 2:
                is_ellipse = parts[1]  # Second column is is_ellipse
                if is_ellipse == 'True':
                    ellipse_lines.append(line)
                else:
                    non_ellipse_lines.append(line)
            else:
                non_ellipse_lines.append(line)  # Default to non-ellipse if parsing fails
    
    print(f"Total samples: {len(data_lines)}")
    print(f"Ellipses: {len(ellipse_lines)}")
    print(f"Non-ellipses: {len(non_ellipse_lines)}")
    
    # Shuffle each group
    random.shuffle(ellipse_lines)
    random.shuffle(non_ellipse_lines)
    
    # Calculate split sizes for each group
    ellipse_val_size = int(len(ellipse_lines) * val_ratio)
    non_ellipse_val_size = int(len(non_ellipse_lines) * val_ratio)
    
    # Split each group
    ellipse_train = ellipse_lines[ellipse_val_size:]
    ellipse_val = ellipse_lines[:ellipse_val_size]
    
    non_ellipse_train = non_ellipse_lines[non_ellipse_val_size:]
    non_ellipse_val = non_ellipse_lines[:non_ellipse_val_size]
    
    # Combine train and val sets
    train_lines = ellipse_train + non_ellipse_train
    val_lines = ellipse_val + non_ellipse_val
    
    # Shuffle the combined sets to mix ellipses and non-ellipses
    random.shuffle(train_lines)
    random.shuffle(val_lines)
    
    print(f"\nAfter split:")
    print(f"Train samples: {len(train_lines)} (Ellipses: {len(ellipse_train)}, Non-ellipses: {len(non_ellipse_train)})")
    print(f"Val samples: {len(val_lines)} (Ellipses: {len(ellipse_val)}, Non-ellipses: {len(non_ellipse_val)})")
    
    # Write training split
    with open(train_output, 'w') as f:
        f.write(header)  # Write header
        f.writelines(train_lines)
    
    # Write validation split
    with open(val_output, 'w') as f:
        f.write(header)  # Write header
        f.writelines(val_lines)
    
    print(f"\nFiles created:")
    print(f"Training split: {train_output}")
    print(f"Validation split: {val_output}")
    
    # Print some statistics
    train_ellipse_ratio = len(ellipse_train) / len(train_lines) if train_lines else 0
    val_ellipse_ratio = len(ellipse_val) / len(val_lines) if val_lines else 0
    original_ellipse_ratio = len(ellipse_lines) / len(data_lines) if data_lines else 0
    
    print(f"\nEllipse ratios:")
    print(f"Original: {original_ellipse_ratio:.3f}")
    print(f"Train: {train_ellipse_ratio:.3f}")
    print(f"Val: {val_ellipse_ratio:.3f}")

if __name__ == "__main__":
    # File paths
    input_file = "../images/train_data.txt"
    train_output = "train_split.txt"
    val_output = "val_split.txt"
    
    # Create the stratified split
    create_stratified_split(input_file, train_output, val_output, val_ratio=0.2, random_state=42)