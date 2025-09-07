#!/usr/bin/env python3
"""
Script to prepare manifest CSV files from the original data format.

This script converts the original .txt format to the standard CSV format
expected by the training and evaluation scripts.
"""

import argparse
import csv
import os
from pathlib import Path


def parse_txt_manifest(txt_path: str) -> list:
    """Parse the original .txt manifest format."""
    rows = []
    
    with open(txt_path, 'r') as f:
        lines = f.readlines()
    
    # Skip header line
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
            
        parts = line.split()
        if len(parts) < 7:
            continue
            
        filepath = parts[0]
        is_ellipse = parts[1] == 'True'
        center_x = int(parts[2].rstrip(','))
        center_y = int(parts[3].rstrip(','))
        angle = int(parts[4].rstrip(','))
        axis_1 = int(parts[5].rstrip(','))
        axis_2 = int(parts[6].rstrip(','))
        
        # Convert to CSV format
        label = 1 if is_ellipse else 0
        cx = center_x if is_ellipse else 0
        cy = center_y if is_ellipse else 0
        a = axis_1 if is_ellipse else 0
        b = axis_2 if is_ellipse else 0
        theta_deg = angle if is_ellipse else 0
        
        rows.append({
            'filepath': filepath,
            'label': label,
            'cx': cx,
            'cy': cy,
            'a': a,
            'b': b,
            'theta_deg': theta_deg
        })
    
    return rows


def write_csv_manifest(rows: list, output_path: str):
    """Write rows to CSV manifest file."""
    fieldnames = ['filepath', 'label', 'cx', 'cy', 'a', 'b', 'theta_deg']
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Convert .txt manifest to CSV format")
    parser.add_argument("--input", required=True, help="Input .txt manifest file")
    parser.add_argument("--output", required=True, help="Output .csv manifest file")
    parser.add_argument("--img-root", default="data/raw", help="Image root directory")
    
    args = parser.parse_args()
    
    # Parse input file
    print(f"Parsing {args.input}...")
    rows = parse_txt_manifest(args.input)
    print(f"Found {len(rows)} samples")
    
    # Update file paths if needed
    if args.img_root:
        for row in rows:
            # Update path to be relative to project root
            if not row['filepath'].startswith(args.img_root):
                row['filepath'] = os.path.join(args.img_root, row['filepath'])
    
    # Write output file
    print(f"Writing {args.output}...")
    write_csv_manifest(rows, args.output)
    print(f"Successfully created manifest with {len(rows)} samples")


if __name__ == "__main__":
    main()