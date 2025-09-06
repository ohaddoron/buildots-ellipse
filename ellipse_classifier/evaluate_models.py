#!/usr/bin/env python3
"""
Comprehensive evaluation pipeline for ellipse detection models.
Generates HTML report comparing multiple models.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math
import cv2
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    precision_recall_curve, auc, balanced_accuracy_score
)
import warnings


# Import your model classes
from ellipse_classifier.model import EllipseNet
from ellipse_classifier.data import EllipseDataset
from ellipse_classifier.transforms import make_eval_transforms
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')

class EllipseEvaluator:
    """Comprehensive evaluator for ellipse detection models."""

    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device

    def load_model(self, model_path: str, model_class=EllipseNet) -> torch.nn.Module:
        """Load a trained model."""
        model = model_class()
        checkpoint = torch.load(model_path, map_location=self.device)

        # Handle different checkpoint formats
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            # Remove 'net.' prefix if present (from Lightning)
            state_dict = {k.replace('net.', ''): v for k, v in state_dict.items()}
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def create_ellipse_mask(self, center: Tuple[float, float], axes: Tuple[float, float],
                            angle: float, img_size: Tuple[int, int]) -> np.ndarray:
        """Create a binary mask for an ellipse."""
        mask = np.zeros(img_size, dtype=np.uint8)
        center_int = (int(center[0]), int(center[1]))
        axes_int = (int(axes[0]), int(axes[1]))
        cv2.ellipse(mask, center_int, axes_int, angle, 0, 360, 255, -1)
        return mask

    def compute_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute IoU between two binary masks."""
        # Convert to binary (0/1) if masks contain values like 255
        mask1_binary = (mask1 > 0).astype(np.uint8)
        mask2_binary = (mask2 > 0).astype(np.uint8)
        
        intersection = np.logical_and(mask1_binary, mask2_binary).sum()
        union = np.logical_or(mask1_binary, mask2_binary).sum()
        return intersection / union if union > 0 else 0.0

    def compute_dice(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute Dice coefficient between two binary masks."""
        # Convert to binary (0/1) if masks contain values like 255
        mask1_binary = (mask1 > 0).astype(np.uint8)
        mask2_binary = (mask2 > 0).astype(np.uint8)
        
        intersection = np.logical_and(mask1_binary, mask2_binary).sum()
        return 2 * intersection / (mask1_binary.sum() + mask2_binary.sum()) if (mask1_binary.sum() + mask2_binary.sum()) > 0 else 0.0

    def sample_ellipse_contour(self, center: Tuple[float, float], axes: Tuple[float, float],
                               angle: float, num_points: int = 100) -> np.ndarray:
        """Sample points on an ellipse contour."""
        t = np.linspace(0, 2 * np.pi, num_points)
        a, b = axes
        cx, cy = center

        # Parametric ellipse equations
        x = a * np.cos(t)
        y = b * np.sin(t)

        # Rotate by angle
        cos_a, sin_a = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        x_rot = x * cos_a - y * sin_a
        y_rot = x * sin_a + y * cos_a

        # Translate to center
        points = np.column_stack([x_rot + cx, y_rot + cy])
        return points

    def chamfer_distance(self, points1: np.ndarray, points2: np.ndarray) -> float:
        """Compute bidirectional Chamfer distance between two point sets."""

        def one_way_chamfer(p1, p2):
            distances = np.sqrt(((p1[:, np.newaxis] - p2[np.newaxis, :]) ** 2).sum(axis=2))
            return np.mean(np.min(distances, axis=1))

        return (one_way_chamfer(points1, points2) + one_way_chamfer(points2, points1)) / 2

    def evaluate_model(self, model: torch.nn.Module, dataloader: DataLoader,
                       model_name: str = "Model") -> Dict:
        """Evaluate a single model and return comprehensive metrics."""

        all_predictions = []
        all_targets = []
        all_is_ellipse_gt = []

        ellipse_metrics = {
            'center_errors': [],
            'center_errors_normalized': [],
            'axis_a_errors': [],
            'axis_b_errors': [],
            'angle_errors': [],
            'angle_errors_elongated': [],  # b/a <= 0.95
            'angle_errors_circular': [],  # 0.95 < b/a <= 0.99
            'iou_scores': [],
            'dice_scores': [],
            'chamfer_distances': []
        }

        with torch.no_grad():
            for batch_idx, (images, y_cls, y_reg, metadata) in enumerate(dataloader):
                images = images.to(self.device)
                y_cls = y_cls.to(self.device)
                y_reg = y_reg.to(self.device)

                # Get predictions
                logits, reg_pred = model(images)

                # Classification predictions
                cls_pred = torch.argmax(logits, dim=1)
                is_ellipse_pred = (cls_pred == 1).cpu().numpy()
                is_ellipse_gt = (y_cls == 1).cpu().numpy()

                all_predictions.extend(is_ellipse_pred)
                all_targets.extend(is_ellipse_gt)
                all_is_ellipse_gt.extend(is_ellipse_gt)

                # Process ellipse samples only
                ellipse_mask = is_ellipse_gt
                if ellipse_mask.any():
                    ellipse_reg_pred = reg_pred[ellipse_mask]
                    ellipse_reg_gt = y_reg[ellipse_mask]
                    ellipse_images = images[ellipse_mask]

                    # Convert predictions and targets to numpy
                    pred_np = ellipse_reg_pred.cpu().numpy()
                    gt_np = ellipse_reg_gt.cpu().numpy()

                    for i in range(len(pred_np)):
                        # Parse predictions (assuming normalized coordinates)
                        px, py, pla, plb, psin, pcos = pred_np[i]
                        tx, ty, tla, tlb, tsin, tcos = gt_np[i]

                        # Convert from normalized to pixel coordinates
                        img_h, img_w = ellipse_images[i].shape[-2:]

                        # Center coordinates
                        pred_cx, pred_cy = px * img_w, py * img_h
                        gt_cx, gt_cy = tx * img_w, ty * img_h

                        # Axis lengths (convert from log space)
                        pred_a, pred_b = np.exp(pla) * img_w, np.exp(plb) * img_h
                        gt_a, gt_b = np.exp(tla) * img_w, np.exp(tlb) * img_h

                        # Angles (convert from sin/cos)
                        pred_angle = np.degrees(np.arctan2(psin, pcos)) / 2.0
                        gt_angle = np.degrees(np.arctan2(tsin, tcos)) / 2.0

                        # Center error
                        center_error = abs(pred_cx - gt_cx) + abs(pred_cy - gt_cy)
                        ellipse_metrics['center_errors'].append(center_error)

                        # Normalized center error
                        max_axis = max(gt_a, gt_b)
                        normalized_center_error = center_error / max_axis if max_axis > 0 else 0
                        ellipse_metrics['center_errors_normalized'].append(normalized_center_error)

                        # Axis errors (relative)
                        axis_a_error = 100 * abs(pred_a - gt_a) / gt_a if gt_a > 0 else 0
                        axis_b_error = 100 * abs(pred_b - gt_b) / gt_b if gt_b > 0 else 0
                        ellipse_metrics['axis_a_errors'].append(axis_a_error)
                        ellipse_metrics['axis_b_errors'].append(axis_b_error)

                        # Angle error (180° symmetric)
                        angle_diff = abs(pred_angle - gt_angle)
                        angle_error = min(angle_diff, 180 - angle_diff)  # 180° symmetry
                        ellipse_metrics['angle_errors'].append(angle_error)

                        # Categorize by shape
                        aspect_ratio = min(gt_a, gt_b) / max(gt_a, gt_b) if max(gt_a, gt_b) > 0 else 1
                        if aspect_ratio <= 0.95:
                            ellipse_metrics['angle_errors_elongated'].append(angle_error)
                        elif aspect_ratio <= 0.99:
                            ellipse_metrics['angle_errors_circular'].append(angle_error)

                        # Shape overlap metrics
                        try:
                            # Create masks
                            gt_mask = self.create_ellipse_mask((gt_cx, gt_cy), (gt_a / 2, gt_b / 2), gt_angle,
                                                               (img_h, img_w))
                            pred_mask = self.create_ellipse_mask((pred_cx, pred_cy), (pred_a / 2, pred_b / 2),
                                                                 pred_angle, (img_h, img_w))

                            # IoU and Dice
                            iou = self.compute_iou(gt_mask, pred_mask)
                            dice = self.compute_dice(gt_mask, pred_mask)
                            ellipse_metrics['iou_scores'].append(iou)
                            ellipse_metrics['dice_scores'].append(dice)

                            # Chamfer distance
                            gt_contour = self.sample_ellipse_contour((gt_cx, gt_cy), (gt_a / 2, gt_b / 2), gt_angle)
                            pred_contour = self.sample_ellipse_contour((pred_cx, pred_cy), (pred_a / 2, pred_b / 2),
                                                                       pred_angle)
                            chamfer_dist = self.chamfer_distance(gt_contour, pred_contour)
                            ellipse_metrics['chamfer_distances'].append(chamfer_dist)

                        except Exception as e:
                            # Skip if mask creation fails
                            pass

        # Compute classification metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        balanced_acc = balanced_accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_predictions, average='binary')

        # PR-AUC
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(all_targets, all_predictions)
            pr_auc = auc(recall_curve, precision_curve)
        except:
            pr_auc = 0.0

        # Compute ellipse regression metrics
        ellipse_results = {}
        for key, values in ellipse_metrics.items():
            if values:
                ellipse_results[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'median': np.median(values),
                    'count': len(values)
                }
            else:
                ellipse_results[key] = {'mean': 0, 'std': 0, 'median': 0, 'count': 0}

        return {
            'model_name': model_name,
            'classification': {
                'accuracy': accuracy,
                'balanced_accuracy': balanced_acc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'pr_auc': pr_auc
            },
            'ellipse_regression': ellipse_results,
            'total_samples': len(all_targets),
            'ellipse_samples': sum(all_is_ellipse_gt)
        }


def generate_html_report(results: List[Dict], output_path: str):
    """Generate a comprehensive HTML report comparing multiple models."""

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Ellipse Detection Model Comparison Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #333; text-align: center; border-bottom: 3px solid #007acc; padding-bottom: 10px; }}
            h2 {{ color: #007acc; margin-top: 30px; }}
            h3 {{ color: #555; margin-top: 20px; }}
            .summary {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 20px 0; }}
            table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #007acc; color: white; }}
            tr:nth-child(even) {{ background-color: #f2f2f2; }}
            .metric {{ font-weight: bold; color: #007acc; }}
            .good {{ color: #28a745; }}
            .fair {{ color: #ffc107; }}
            .poor {{ color: #dc3545; }}
            .section {{ margin: 30px 0; }}
            .model-header {{ background-color: #e9ecef; padding: 10px; border-radius: 5px; margin: 10px 0; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Ellipse Detection Model Comparison Report</h1>
            
            <div class="summary">
                <h3>Summary</h3>
                <p><strong>Models Evaluated:</strong> {len(results)}</p>
                <p><strong>Total Samples:</strong> {results[0]['total_samples'] if results else 0}</p>
                <p><strong>Ellipse Samples:</strong> {results[0]['ellipse_samples'] if results else 0}</p>
                <p><strong>Generated:</strong> {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
    """

    # Classification metrics comparison
    html_content += """
            <div class="section">
                <h2>Classification Performance</h2>
                <table>
                    <tr>
                        <th>Model</th>
                        <th>Accuracy</th>
                        <th>Balanced Accuracy</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1 Score</th>
                        <th>PR-AUC</th>
                    </tr>
    """

    for result in results:
        cls = result['classification']
        html_content += f"""
                    <tr>
                        <td class="metric">{result['model_name']}</td>
                        <td class="{'good' if cls['accuracy'] > 0.9 else 'fair' if cls['accuracy'] > 0.8 else 'poor'}">{cls['accuracy']:.3f}</td>
                        <td class="{'good' if cls['balanced_accuracy'] > 0.9 else 'fair' if cls['balanced_accuracy'] > 0.8 else 'poor'}">{cls['balanced_accuracy']:.3f}</td>
                        <td class="{'good' if cls['precision'] > 0.9 else 'fair' if cls['precision'] > 0.8 else 'poor'}">{cls['precision']:.3f}</td>
                        <td class="{'good' if cls['recall'] > 0.9 else 'fair' if cls['recall'] > 0.8 else 'poor'}">{cls['recall']:.3f}</td>
                        <td class="{'good' if cls['f1'] > 0.9 else 'fair' if cls['f1'] > 0.8 else 'poor'}">{cls['f1']:.3f}</td>
                        <td class="{'good' if cls['pr_auc'] > 0.9 else 'fair' if cls['pr_auc'] > 0.8 else 'poor'}">{cls['pr_auc']:.3f}</td>
                    </tr>
        """

    html_content += """
                </table>
            </div>
    """

    # Ellipse regression metrics
    html_content += """
            <div class="section">
                <h2>Ellipse Regression Performance</h2>
                <h3>Center Localization</h3>
                <table>
                    <tr>
                        <th>Model</th>
                        <th>Center MAE (px)</th>
                        <th>Normalized Center MAE</th>
                    </tr>
    """

    for result in results:
        ellipse = result['ellipse_regression']
        center_mae = ellipse['center_errors']['mean']
        norm_center_mae = ellipse['center_errors_normalized']['mean']
        html_content += f"""
                    <tr>
                        <td class="metric">{result['model_name']}</td>
                        <td class="{'good' if center_mae < 5 else 'fair' if center_mae < 10 else 'poor'}">{center_mae:.2f} ± {ellipse['center_errors']['std']:.2f}</td>
                        <td class="{'good' if norm_center_mae < 0.1 else 'fair' if norm_center_mae < 0.2 else 'poor'}">{norm_center_mae:.3f} ± {ellipse['center_errors_normalized']['std']:.3f}</td>
                    </tr>
        """

    html_content += """
                </table>
                
                <h3>Axis Length Prediction</h3>
                <table>
                    <tr>
                        <th>Model</th>
                        <th>Axis A Error (%)</th>
                        <th>Axis B Error (%)</th>
                        <th>Mean Axis Error (%)</th>
                    </tr>
    """

    for result in results:
        ellipse = result['ellipse_regression']
        axis_a_error = ellipse['axis_a_errors']['mean']
        axis_b_error = ellipse['axis_b_errors']['mean']
        mean_axis_error = (axis_a_error + axis_b_error) / 2
        html_content += f"""
                    <tr>
                        <td class="metric">{result['model_name']}</td>
                        <td class="{'good' if axis_a_error < 10 else 'fair' if axis_a_error < 20 else 'poor'}">{axis_a_error:.1f} ± {ellipse['axis_a_errors']['std']:.1f}</td>
                        <td class="{'good' if axis_b_error < 10 else 'fair' if axis_b_error < 20 else 'poor'}">{axis_b_error:.1f} ± {ellipse['axis_b_errors']['std']:.1f}</td>
                        <td class="{'good' if mean_axis_error < 10 else 'fair' if mean_axis_error < 20 else 'poor'}">{mean_axis_error:.1f}</td>
                    </tr>
        """

    html_content += """
                </table>
                
                <h3>Angle Prediction</h3>
                <table>
                    <tr>
                        <th>Model</th>
                        <th>All Ellipses (deg)</th>
                        <th>Elongated Only (deg)</th>
                        <th>Near-Circular (deg)</th>
                    </tr>
    """

    for result in results:
        ellipse = result['ellipse_regression']
        all_angle_error = ellipse['angle_errors']['mean']
        elongated_angle_error = ellipse['angle_errors_elongated']['mean']
        circular_angle_error = ellipse['angle_errors_circular']['mean']
        html_content += f"""
                    <tr>
                        <td class="metric">{result['model_name']}</td>
                        <td class="{'good' if all_angle_error < 10 else 'fair' if all_angle_error < 20 else 'poor'}">{all_angle_error:.1f} ± {ellipse['angle_errors']['std']:.1f}</td>
                        <td class="{'good' if elongated_angle_error < 10 else 'fair' if elongated_angle_error < 20 else 'poor'}">{elongated_angle_error:.1f} ± {ellipse['angle_errors_elongated']['std']:.1f}</td>
                        <td class="{'good' if circular_angle_error < 15 else 'fair' if circular_angle_error < 30 else 'poor'}">{circular_angle_error:.1f} ± {ellipse['angle_errors_circular']['std']:.1f}</td>
                    </tr>
        """

    html_content += """
                </table>
                
                <h3>Shape Overlap</h3>
                <table>
                    <tr>
                        <th>Model</th>
                        <th>IoU</th>
                        <th>Dice</th>
                        <th>Chamfer Distance (px)</th>
                    </tr>
    """

    for result in results:
        ellipse = result['ellipse_regression']
        iou = ellipse['iou_scores']['mean']
        dice = ellipse['dice_scores']['mean']
        chamfer = ellipse['chamfer_distances']['mean']
        html_content += f"""
                    <tr>
                        <td class="metric">{result['model_name']}</td>
                        <td class="{'good' if iou > 0.8 else 'fair' if iou > 0.6 else 'poor'}">{iou:.3f} ± {ellipse['iou_scores']['std']:.3f}</td>
                        <td class="{'good' if dice > 0.8 else 'fair' if dice > 0.6 else 'poor'}">{dice:.3f} ± {ellipse['dice_scores']['std']:.3f}</td>
                        <td class="{'good' if chamfer < 5 else 'fair' if chamfer < 10 else 'poor'}">{chamfer:.2f} ± {ellipse['chamfer_distances']['std']:.2f}</td>
                    </tr>
        """

    html_content += """
                </table>
            </div>
    """

    # Detailed per-model breakdown
    html_content += """
            <div class="section">
                <h2>Detailed Model Breakdown</h2>
    """

    for result in results:
        html_content += f"""
                <div class="model-header">
                    <h3>{result['model_name']}</h3>
                </div>
                <p><strong>Total Samples:</strong> {result['total_samples']}</p>
                <p><strong>Ellipse Samples:</strong> {result['ellipse_samples']}</p>
                
                <h4>Classification Metrics</h4>
                <ul>
                    <li>Accuracy: {result['classification']['accuracy']:.3f}</li>
                    <li>Balanced Accuracy: {result['classification']['balanced_accuracy']:.3f}</li>
                    <li>Precision: {result['classification']['precision']:.3f}</li>
                    <li>Recall: {result['classification']['recall']:.3f}</li>
                    <li>F1 Score: {result['classification']['f1']:.3f}</li>
                    <li>PR-AUC: {result['classification']['pr_auc']:.3f}</li>
                </ul>
                
                <h4>Ellipse Regression Sample Counts</h4>
                <ul>
                    <li>Center Errors: {result['ellipse_regression']['center_errors']['count']}</li>
                    <li>Angle Errors (All): {result['ellipse_regression']['angle_errors']['count']}</li>
                    <li>Angle Errors (Elongated): {result['ellipse_regression']['angle_errors_elongated']['count']}</li>
                    <li>Angle Errors (Circular): {result['ellipse_regression']['angle_errors_circular']['count']}</li>
                    <li>Shape Overlap: {result['ellipse_regression']['iou_scores']['count']}</li>
                </ul>
        """

    html_content += """
            </div>
            
            <div class="section">
                <h2>Notes</h2>
                <ul>
                    <li><strong>Color Coding:</strong> Green (Good), Yellow (Fair), Red (Poor)</li>
                    <li><strong>Elongated Ellipses:</strong> b/a ≤ 0.95</li>
                    <li><strong>Near-Circular Ellipses:</strong> 0.95 < b/a ≤ 0.99</li>
                    <li><strong>Normalized Center MAE:</strong> Divided by max(a,b) of ground truth</li>
                    <li><strong>Angle Error:</strong> 180° symmetric (min(Δθ, 180°-Δθ))</li>
                    <li><strong>Shape Overlap:</strong> Computed using rasterized ellipse masks</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"HTML report generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate ellipse detection models')
    parser.add_argument('--models', nargs='+', required=True,
                        help='List of model paths and descriptions (format: "path:description")')
    parser.add_argument('--test-manifest', required=True, help='Validation manifest file')
    parser.add_argument("--img-root", default=None, help="Root directory for images")
    parser.add_argument('--output', default='model_comparison_report.html',
                        help='Output HTML report path')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for evaluation')
    parser.add_argument('--img-size', type=int, default=64, help='Image size')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of data loader workers')

    args = parser.parse_args()

    # Parse model configurations
    model_configs = []
    for model_spec in args.models:
        if ':' in model_spec:
            path, description = model_spec.split(':', 1)
            model_configs.append((path.strip(), description.strip()))
        else:
            model_configs.append((model_spec.strip(), f"Model from {model_spec}"))

    # Create evaluator
    evaluator = EllipseEvaluator()

    # Create dataset and dataloader
    transforms = make_eval_transforms(args.img_size)
    dataset = EllipseDataset(args.test_manifest,
                             img_root=args.img_root)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    print(f"Evaluating {len(model_configs)} models on {len(dataset)} samples...")

    # Evaluate each model
    results = []
    for model_path, model_description in model_configs:
        print(f"\nEvaluating: {model_description}")
        print(f"   Model path: {model_path}")

        try:
            model = evaluator.load_model(model_path)
            result = evaluator.evaluate_model(model, dataloader, model_description)
            results.append(result)
            print(f"   Evaluation completed")
        except Exception as e:
            print(f"   Error evaluating model: {e}")
            continue

    if not results:
        print("No models were successfully evaluated!")
        return

    # Generate HTML report
    generate_html_report(results, args.output)
    print(f"\nEvaluation complete! Report saved to: {args.output}")


if __name__ == "__main__":
    main()
