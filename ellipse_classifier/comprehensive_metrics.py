#!/usr/bin/env python3
"""
Comprehensive evaluation metrics for ellipse detection models.
Implements all the metrics requested for classification and regression evaluation.
"""

import numpy as np
import torch
import cv2
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    precision_recall_curve, auc, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')


class ComprehensiveEllipseMetrics:
    """
    Comprehensive metrics calculator for ellipse detection models.
    
    Implements:
    A) Classification metrics (line vs ellipse)
    B) Ellipse regression metrics (center, axes, angle errors)
    C) Shape overlap metrics (IoU/Dice)
    D) Contour geometry metrics (Chamfer distance)
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        # Classification
        self.all_predictions = []
        self.all_targets = []
        self.all_logits = []
        
        # Regression (only for ellipse samples)
        self.ellipse_predictions = []
        self.ellipse_targets = []
        self.ellipse_image_wh = []  # Image width/height for normalization
        
        # Shape overlap
        self.shape_overlaps = []
        
        # Contour geometry
        self.chamfer_distances = []
    
    def update(self, 
               logits: torch.Tensor,
               reg_predictions: torch.Tensor, 
               targets_cls: torch.Tensor,
               targets_reg: torch.Tensor,
               image_wh: torch.Tensor,
               compute_shape_metrics: bool = True):
        """
        Update metrics with a batch of predictions.
        
        Args:
            logits: Classification logits (B, 2)
            reg_predictions: Regression predictions (B, 6) [cx, cy, log_a, log_b, sin_2θ, cos_2θ]
            targets_cls: Classification targets (B,)
            targets_reg: Regression targets (B, 6)
            image_wh: Image width/height (B, 2)
            compute_shape_metrics: Whether to compute expensive shape metrics
        """
        # Convert to numpy for easier computation
        logits_np = logits.detach().cpu().numpy()
        reg_pred_np = reg_predictions.detach().cpu().numpy()
        targets_cls_np = targets_cls.detach().cpu().numpy()
        targets_reg_np = targets_reg.detach().cpu().numpy()
        image_wh_np = image_wh.detach().cpu().numpy()
        
        # Store classification data
        predictions = np.argmax(logits_np, axis=1)
        self.all_predictions.extend(predictions)
        self.all_targets.extend(targets_cls_np)
        self.all_logits.extend(logits_np)
        
        # Store regression data for ellipse samples only
        ellipse_mask = (targets_cls_np == 1)
        if ellipse_mask.any():
            self.ellipse_predictions.extend(reg_pred_np[ellipse_mask])
            self.ellipse_targets.extend(targets_reg_np[ellipse_mask])
            self.ellipse_image_wh.extend(image_wh_np[ellipse_mask])
            
            # Compute shape metrics if requested
            if compute_shape_metrics:
                self._compute_shape_metrics_batch(
                    reg_pred_np[ellipse_mask],
                    targets_reg_np[ellipse_mask],
                    image_wh_np[ellipse_mask]
                )
    
    def _compute_shape_metrics_batch(self, pred_reg, target_reg, image_wh):
        """Compute shape overlap and contour metrics for a batch."""
        for i in range(len(pred_reg)):
            try:
                # Convert to pixel coordinates
                pred_ellipse = self._reg_to_ellipse_params(pred_reg[i], image_wh[i])
                target_ellipse = self._reg_to_ellipse_params(target_reg[i], image_wh[i])
                
                # Compute IoU/Dice
                iou, dice = self._compute_ellipse_iou_dice(pred_ellipse, target_ellipse, image_wh[i])
                self.shape_overlaps.append({'iou': iou, 'dice': dice})
                
                # Compute Chamfer distance
                chamfer_dist = self._compute_chamfer_distance(pred_ellipse, target_ellipse)
                self.chamfer_distances.append(chamfer_dist)
                
            except Exception as e:
                # Skip problematic samples
                continue
    
    def _reg_to_ellipse_params(self, reg_params, image_wh):
        """Convert regression parameters to ellipse parameters."""
        W, H = image_wh
        
        # Center (denormalize from [-1,1] to [0,1] then to pixels)
        cx = (reg_params[0] + 1) * 0.5 * W
        cy = (reg_params[1] + 1) * 0.5 * H
        
        # Axes (convert from log-space to pixels)
        a = np.exp(reg_params[2]) * W
        b = np.exp(reg_params[3]) * H
        
        # Angle (convert from sin(2θ), cos(2θ) to degrees)
        sin_2theta = reg_params[4]
        cos_2theta = reg_params[5]
        theta_rad = np.arctan2(sin_2theta, cos_2theta) / 2
        theta_deg = np.degrees(theta_rad)
        
        return {
            'center': (cx, cy),
            'axes': (a, b),
            'angle': theta_deg
        }
    
    def _compute_ellipse_iou_dice(self, pred_ellipse, target_ellipse, image_wh, mask_size=224):
        """Compute IoU and Dice between two ellipses using rasterized masks."""
        W, H = image_wh
        scale = min(mask_size / W, mask_size / H)
        
        # Create masks
        pred_mask = self._create_ellipse_mask(pred_ellipse, mask_size, scale)
        target_mask = self._create_ellipse_mask(target_ellipse, mask_size, scale)
        
        # Compute IoU and Dice
        intersection = np.logical_and(pred_mask, target_mask).sum()
        union = np.logical_or(pred_mask, target_mask).sum()
        
        if union == 0:
            return 0.0, 0.0
        
        iou = intersection / union
        dice = 2 * intersection / (pred_mask.sum() + target_mask.sum())
        
        return float(iou), float(dice)
    
    def _create_ellipse_mask(self, ellipse_params, mask_size, scale):
        """Create a binary mask for an ellipse."""
        mask = np.zeros((mask_size, mask_size), dtype=np.uint8)
        
        center = ellipse_params['center']
        axes = ellipse_params['axes']
        angle = ellipse_params['angle']
        
        # Scale parameters
        center_scaled = (center[0] * scale, center[1] * scale)
        axes_scaled = (axes[0] * scale, axes[1] * scale)
        
        # Ensure center is within bounds
        center_scaled = (
            max(0, min(mask_size-1, center_scaled[0])),
            max(0, min(mask_size-1, center_scaled[1]))
        )
        
        # Draw ellipse
        cv2.ellipse(mask, 
                   (int(center_scaled[0]), int(center_scaled[1])),
                   (int(axes_scaled[0]/2), int(axes_scaled[1]/2)),
                   angle, 0, 360, 1, -1)
        
        return mask.astype(bool)
    
    def _compute_chamfer_distance(self, pred_ellipse, target_ellipse, num_points=100):
        """Compute bidirectional Chamfer distance between ellipse contours."""
        # Sample points on both ellipses
        pred_points = self._sample_ellipse_contour(pred_ellipse, num_points)
        target_points = self._sample_ellipse_contour(target_ellipse, num_points)
        
        # Compute bidirectional Chamfer distance
        dist_pred_to_target = self._chamfer_distance_direction(pred_points, target_points)
        dist_target_to_pred = self._chamfer_distance_direction(target_points, pred_points)
        
        return (dist_pred_to_target + dist_target_to_pred) / 2
    
    def _sample_ellipse_contour(self, ellipse_params, num_points):
        """Sample points on an ellipse contour."""
        center = ellipse_params['center']
        axes = ellipse_params['axes']
        angle = ellipse_params['angle']
        
        # Generate angles
        angles = np.linspace(0, 2*np.pi, num_points)
        
        # Ellipse parametric equations
        a, b = axes
        x = center[0] + a/2 * np.cos(angles)
        y = center[1] + b/2 * np.sin(angles)
        
        # Rotate if needed
        if angle != 0:
            angle_rad = np.radians(angle)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            x_rot = (x - center[0]) * cos_a - (y - center[1]) * sin_a + center[0]
            y_rot = (x - center[0]) * sin_a + (y - center[1]) * cos_a + center[1]
            x, y = x_rot, y_rot
        
        return np.column_stack([x, y])
    
    def _chamfer_distance_direction(self, points1, points2):
        """Compute Chamfer distance from points1 to points2."""
        distances = []
        for p1 in points1:
            min_dist = np.min(np.linalg.norm(points2 - p1, axis=1))
            distances.append(min_dist)
        return np.mean(distances)
    
    def compute_metrics(self) -> Dict:
        """Compute all metrics from accumulated data."""
        if not self.all_predictions:
            return self._empty_metrics()
        
        metrics = {}
        
        # A) Classification metrics
        metrics['classification'] = self._compute_classification_metrics()
        
        # B) Regression metrics (only for ellipse samples)
        if self.ellipse_predictions:
            metrics['regression'] = self._compute_regression_metrics()
        else:
            metrics['regression'] = self._empty_regression_metrics()
        
        # C) Shape overlap metrics
        if self.shape_overlaps:
            metrics['shape_overlap'] = self._compute_shape_overlap_metrics()
        else:
            metrics['shape_overlap'] = self._empty_shape_overlap_metrics()
        
        # D) Contour geometry metrics
        if self.chamfer_distances:
            metrics['contour_geometry'] = self._compute_contour_geometry_metrics()
        else:
            metrics['contour_geometry'] = self._empty_contour_geometry_metrics()
        
        # Dataset info
        metrics['dataset_info'] = {
            'total_samples': len(self.all_predictions),
            'ellipse_samples': len(self.ellipse_predictions),
            'line_samples': len(self.all_predictions) - len(self.ellipse_predictions)
        }
        
        return metrics
    
    def _compute_classification_metrics(self) -> Dict:
        """Compute classification metrics."""
        predictions = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        logits = np.array(self.all_logits)
        
        # Basic metrics
        accuracy = accuracy_score(targets, predictions)
        balanced_acc = balanced_accuracy_score(targets, predictions)
        
        # Precision, Recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, predictions, average='macro', zero_division=0
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            targets, predictions, average=None, zero_division=0
        )
        
        # PR-AUC
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(
                targets, logits[:, 1]  # Use ellipse class probabilities
            )
            pr_auc = auc(recall_curve, precision_curve)
        except:
            pr_auc = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions)
        
        return {
            'accuracy': float(accuracy),
            'balanced_accuracy': float(balanced_acc),
            'precision_macro': float(precision),
            'recall_macro': float(recall),
            'f1_macro': float(f1),
            'precision_per_class': {
                'line': float(precision_per_class[0]),
                'ellipse': float(precision_per_class[1])
            },
            'recall_per_class': {
                'line': float(recall_per_class[0]),
                'ellipse': float(recall_per_class[1])
            },
            'f1_per_class': {
                'line': float(f1_per_class[0]),
                'ellipse': float(f1_per_class[1])
            },
            'pr_auc': float(pr_auc),
            'confusion_matrix': cm.tolist()
        }
    
    def _compute_regression_metrics(self) -> Dict:
        """Compute regression metrics for ellipse samples."""
        pred_reg = np.array(self.ellipse_predictions)
        target_reg = np.array(self.ellipse_targets)
        image_wh = np.array(self.ellipse_image_wh)
        
        # Convert to pixel coordinates
        pred_centers = self._denormalize_centers(pred_reg[:, :2], image_wh)
        target_centers = self._denormalize_centers(target_reg[:, :2], image_wh)
        
        pred_axes = self._denormalize_axes(pred_reg[:, 2:4], image_wh)
        target_axes = self._denormalize_axes(target_reg[:, 2:4], image_wh)
        
        pred_angles = self._denormalize_angles(pred_reg[:, 4:6])
        target_angles = self._denormalize_angles(target_reg[:, 4:6])
        
        # Center error
        center_errors = np.abs(pred_centers - target_centers)
        center_mae_px = np.mean(center_errors.sum(axis=1))
        
        # Normalized center MAE
        max_axes = np.maximum(target_axes[:, 0], target_axes[:, 1])
        normalized_center_errors = center_errors.sum(axis=1) / max_axes
        normalized_center_mae = np.mean(normalized_center_errors)
        
        # Axes relative error
        axes_a_rel_error = np.abs(pred_axes[:, 0] - target_axes[:, 0]) / target_axes[:, 0] * 100
        axes_b_rel_error = np.abs(pred_axes[:, 1] - target_axes[:, 1]) / target_axes[:, 1] * 100
        axes_rel_error_mean = (axes_a_rel_error + axes_b_rel_error) / 2
        
        # Angle error (180° symmetry)
        angle_errors = self._compute_angle_errors(pred_angles, target_angles)
        
        # Separate metrics for different ellipse shapes
        b_over_a = target_axes[:, 1] / target_axes[:, 0]
        near_circles_mask = b_over_a > 0.95
        almost_circles_mask = (b_over_a > 0.95) & (b_over_a <= 0.99)
        regular_ellipses_mask = b_over_a <= 0.95
        
        return {
            'center_mae_px': float(center_mae_px),
            'normalized_center_mae': float(normalized_center_mae),
            'axes_a_rel_error_pct': float(np.mean(axes_a_rel_error)),
            'axes_b_rel_error_pct': float(np.mean(axes_b_rel_error)),
            'axes_rel_error_mean_pct': float(np.mean(axes_rel_error_mean)),
            'angle_mae_deg': float(np.mean(angle_errors)),
            'angle_mae_deg_regular_ellipses': float(np.mean(angle_errors[regular_ellipses_mask])) if regular_ellipses_mask.any() else 0.0,
            'angle_mae_deg_almost_circles': float(np.mean(angle_errors[almost_circles_mask])) if almost_circles_mask.any() else 0.0,
            'num_regular_ellipses': int(regular_ellipses_mask.sum()),
            'num_almost_circles': int(almost_circles_mask.sum()),
            'num_near_circles': int(near_circles_mask.sum())
        }
    
    def _denormalize_centers(self, centers, image_wh):
        """Convert centers from [-1,1] to pixel coordinates."""
        return (centers + 1) * 0.5 * image_wh
    
    def _denormalize_axes(self, axes_log, image_wh):
        """Convert axes from log-space to pixel coordinates."""
        return np.exp(axes_log) * image_wh
    
    def _denormalize_angles(self, angles_sincos):
        """Convert angles from sin(2θ), cos(2θ) to degrees."""
        angles_rad = np.arctan2(angles_sincos[:, 0], angles_sincos[:, 1]) / 2
        return np.degrees(angles_rad)
    
    def _compute_angle_errors(self, pred_angles, target_angles):
        """Compute angle errors with 180° symmetry."""
        # Handle 180° symmetry
        angle_diff = np.abs(pred_angles - target_angles)
        angle_diff = np.minimum(angle_diff, 180 - angle_diff)
        return angle_diff
    
    def _compute_shape_overlap_metrics(self) -> Dict:
        """Compute shape overlap metrics."""
        ious = [s['iou'] for s in self.shape_overlaps]
        dices = [s['dice'] for s in self.shape_overlaps]
        
        return {
            'mask_iou_mean': float(np.mean(ious)),
            'mask_iou_std': float(np.std(ious)),
            'mask_dice_mean': float(np.mean(dices)),
            'mask_dice_std': float(np.std(dices))
        }
    
    def _compute_contour_geometry_metrics(self) -> Dict:
        """Compute contour geometry metrics."""
        return {
            'chamfer_distance_mean': float(np.mean(self.chamfer_distances)),
            'chamfer_distance_std': float(np.std(self.chamfer_distances))
        }
    
    def _empty_metrics(self) -> Dict:
        """Return empty metrics structure."""
        return {
            'classification': self._empty_classification_metrics(),
            'regression': self._empty_regression_metrics(),
            'shape_overlap': self._empty_shape_overlap_metrics(),
            'contour_geometry': self._empty_contour_geometry_metrics(),
            'dataset_info': {'total_samples': 0, 'ellipse_samples': 0, 'line_samples': 0}
        }
    
    def _empty_classification_metrics(self) -> Dict:
        return {
            'accuracy': 0.0, 'balanced_accuracy': 0.0,
            'precision_macro': 0.0, 'recall_macro': 0.0, 'f1_macro': 0.0,
            'precision_per_class': {'line': 0.0, 'ellipse': 0.0},
            'recall_per_class': {'line': 0.0, 'ellipse': 0.0},
            'f1_per_class': {'line': 0.0, 'ellipse': 0.0},
            'pr_auc': 0.0, 'confusion_matrix': [[0, 0], [0, 0]]
        }
    
    def _empty_regression_metrics(self) -> Dict:
        return {
            'center_mae_px': 0.0, 'normalized_center_mae': 0.0,
            'axes_a_rel_error_pct': 0.0, 'axes_b_rel_error_pct': 0.0, 'axes_rel_error_mean_pct': 0.0,
            'angle_mae_deg': 0.0, 'angle_mae_deg_regular_ellipses': 0.0, 'angle_mae_deg_almost_circles': 0.0,
            'num_regular_ellipses': 0, 'num_almost_circles': 0, 'num_near_circles': 0
        }
    
    def _empty_shape_overlap_metrics(self) -> Dict:
        return {
            'mask_iou_mean': 0.0, 'mask_iou_std': 0.0,
            'mask_dice_mean': 0.0, 'mask_dice_std': 0.0
        }
    
    def _empty_contour_geometry_metrics(self) -> Dict:
        return {
            'chamfer_distance_mean': 0.0, 'chamfer_distance_std': 0.0
        }