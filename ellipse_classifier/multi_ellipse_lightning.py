import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import make_grid
import cv2

# Local imports
from ellipse_classifier.multi_ellipse_model import MultiEllipseNet, soft_dice_loss, create_ellipse_mask
from ellipse_classifier.losses import total_loss
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecisionRecallCurve
from torchmetrics import MeanMetric

from ellipse_classifier.metrics import (
    angle_mae_deg, angle_mae_deg180, center_px_error
)
from ellipse_classifier.comprehensive_metrics import ComprehensiveEllipseMetrics


class MultiEllipseLitModule(pl.LightningModule):
    """
    PyTorch Lightning module for multi-ellipse detection.
    
    This module handles:
    - Multiple ellipse detection (up to 3 ellipses per image)
    - Ranking of ellipses to find the correct one
    - Training with soft Dice loss for ranking
    - Same interface as EllipseLitModule for compatibility
    """
    
    def __init__(self,
                 lr: float = 3e-4,
                 weight_decay: float = 1e-4,
                 lambda_reg: float = 1.0,
                 w_center: float = 1.0,
                 w_axes: float = 1.0,
                 w_angle: float = 1.0,
                 lambda_ranking: float = 0.5,  # Weight for ranking loss
                 circularity_weight: bool = True,
                 min_circularity_weight: float = 0.1,
                 # Phase training parameters
                 training_phase: str = "phase1",
                 angle_warmup_epochs: int = 10,
                 circularity_threshold: float = 0.9,
                 pretrained_backbone: bool = True,
                 max_ellipses: int = 3,
                 ranking_strategy: str = "learned",  # Ranking strategy for multi-ellipse selection
                 # Additional loss parameters
                 use_huber: bool = False,
                 huber_delta: float = 1.0,
                 eps: float = 1e-8):
        super().__init__()
        self.save_hyperparameters()
        
        # Store hyperparameters as instance attributes
        self.lr = lr
        self.weight_decay = weight_decay
        self.lambda_reg = lambda_reg
        self.w_center = w_center
        self.w_axes = w_axes
        self.w_angle = w_angle
        self.lambda_ranking = lambda_ranking
        self.circularity_weight = circularity_weight
        self.min_circularity_weight = min_circularity_weight
        self.training_phase = training_phase
        self.angle_warmup_epochs = angle_warmup_epochs
        self.circularity_threshold = circularity_threshold
        self.use_huber = use_huber
        self.huber_delta = huber_delta
        self.eps = eps
        
        # Use the new multi-ellipse network
        self.net = MultiEllipseNet(
            pretrained=pretrained_backbone, 
            max_ellipses=max_ellipses,
            ranking_strategy=ranking_strategy
        )
        self.max_ellipses = max_ellipses
        self.ranking_strategy = ranking_strategy

        # --- classification metrics (2 classes: line=0, ellipse=1)
        self.train_acc = MulticlassAccuracy(num_classes=2)
        self.train_f1 = MulticlassF1Score(num_classes=2, average="macro")
        self.train_pr_curve = MulticlassPrecisionRecallCurve(num_classes=2)
        self.val_acc = MulticlassAccuracy(num_classes=2)
        self.val_f1 = MulticlassF1Score(num_classes=2, average="macro")
        self.val_pr_curve = MulticlassPrecisionRecallCurve(num_classes=2)

        # --- regression metrics (epoch-aggregated means)
        self.val_center_px = MeanMetric()
        self.val_axes_rel_a = MeanMetric()
        self.val_axes_rel_b = MeanMetric()
        self.val_angle_deg = MeanMetric()

        # --- comprehensive metrics for detailed evaluation
        self.comprehensive_metrics = ComprehensiveEllipseMetrics()
        self.use_comprehensive_metrics = True

        self._worst_items = []
        self._best_items = []
        self.worst_frac = 0.05  # worst 5%
        self.best_frac = 0.05  # best 5%
        self.worst_max_log = 64  # cap logged images
        self.best_max_log = 64  # cap logged images

    def forward(self, x):
        """Forward pass that maintains the same interface as EllipseLitModule."""
        return self.net(x)

    def get_angle_warmup_factor(self):
        """Get angle loss warmup factor based on current epoch."""
        if self.training_phase == "phase1":
            return 0.0
        elif self.training_phase == "phase2":
            if self.current_epoch < self.angle_warmup_epochs:
                return self.current_epoch / self.angle_warmup_epochs
            else:
                return 1.0
        else:
            return 1.0

    def find_best_ellipse_match(self, multi_reg, targets_reg, image_wh):
        """
        Find the best matching ellipse for each sample based on soft Dice loss.
        
        Args:
            multi_reg: Multi-ellipse predictions [batch_size, max_ellipses, 6]
            targets_reg: Ground truth ellipse [batch_size, 6]
            image_wh: Image dimensions [batch_size, 2]
        
        Returns:
            best_ellipse_idx: Index of best ellipse for each sample [batch_size]
            best_ellipse_reg: Best ellipse parameters [batch_size, 6]
        """
        batch_size = multi_reg.shape[0]
        device = multi_reg.device
        
        # Create ground truth masks
        gt_masks = create_ellipse_mask(targets_reg, img_size=224, device=device)
        
        # Create predicted masks for all ellipses
        pred_masks = create_ellipse_mask(multi_reg, img_size=224, device=device)  # [batch_size, max_ellipses, 224, 224]
        
        # Compute soft Dice loss for each ellipse
        dice_losses = []
        for i in range(self.max_ellipses):
            # Compute dice loss for each sample individually
            pred_mask_i = pred_masks[:, i]  # [batch_size, 224, 224]
            intersection = (pred_mask_i * gt_masks).sum(dim=(1, 2))  # [batch_size]
            union = pred_mask_i.sum(dim=(1, 2)) + gt_masks.sum(dim=(1, 2))  # [batch_size]
            dice = (2.0 * intersection + 1e-6) / (union + 1e-6)  # [batch_size]
            dice_loss = 1.0 - dice  # [batch_size]
            dice_losses.append(dice_loss)
        
        # Stack dice losses: [batch_size, max_ellipses]
        dice_losses = torch.stack(dice_losses, dim=1)
        
        # Find the ellipse with minimum dice loss (best match)
        best_ellipse_idx = torch.argmin(dice_losses, dim=1)  # [batch_size]
        
        # Extract best ellipse parameters
        best_ellipse_reg = multi_reg[torch.arange(batch_size), best_ellipse_idx]  # [batch_size, 6]
        
        return best_ellipse_idx, best_ellipse_reg

    def training_step(self, batch, batch_idx):
        xb, yb_cls, yb_reg, img_wh = batch  # img_wh: (B,2) [w,h]
        
        # Forward pass with ranking information
        logits, multi_reg, ranking_scores, best_ellipse_idx = self.net.forward_with_ranking(xb)
        
        # Find best matching ellipse based on soft Dice loss
        best_match_idx, best_match_reg = self.find_best_ellipse_match(multi_reg, yb_reg, img_wh)
        
        # Total loss (classification + regression on best matching ellipse)
        loss, ce, reg_loss, center_loss, axes_loss, angle_loss = total_loss(
            logits, best_match_reg, yb_cls, yb_reg,
            lambda_reg=self.lambda_reg,
            w_center=self.w_center, w_axes=self.w_axes, w_angle=self.w_angle,
            circularity_weight=self.circularity_weight,
            min_circularity_weight=self.min_circularity_weight,
            training_phase=self.training_phase,
            angle_warmup_factor=self.get_angle_warmup_factor(),
            circularity_threshold=self.circularity_threshold,
            use_huber=self.use_huber,
            huber_delta=self.huber_delta,
            eps=self.eps,
            centers_mode="01",  # Match normalize_params center_mode="01"
            angles_mode="double",  # Match normalize_params sin(2θ), cos(2θ)
        )
        
        # Ranking loss: encourage the ranking head to predict the best matching ellipse
        ranking_loss = torch.nn.functional.cross_entropy(ranking_scores, best_match_idx)
        
        # Total loss (classification + regression + ranking)
        total_loss_value = loss + self.lambda_ranking * ranking_loss
        
        # Update metrics
        preds = torch.argmax(logits, dim=1)
        self.train_acc.update(preds, yb_cls)
        self.train_f1.update(preds, yb_cls)
        self.train_pr_curve.update(logits, yb_cls)
        
        # Log losses
        self.log("train/loss", total_loss_value, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/ce", ce, on_step=True, on_epoch=True)
        self.log("train/reg_loss", reg_loss, on_step=True, on_epoch=True)
        self.log("train/ranking_loss", ranking_loss, on_step=True, on_epoch=True)
        self.log("train/center_loss", center_loss, on_step=True, on_epoch=True)
        self.log("train/axes_loss", axes_loss, on_step=True, on_epoch=True)
        self.log("train/angle_loss", angle_loss, on_step=True, on_epoch=True)
        
        return total_loss_value

    def validation_step(self, batch, batch_idx):
        xb, yb_cls, yb_reg, img_wh = batch  # img_wh: (B,2) [w,h]
        
        # Forward pass (returns best ellipse, maintaining interface compatibility)
        logits, reg = self.net(xb)
        
        # Find best matching ellipse for validation metrics
        _, multi_reg, _, _ = self.net.forward_with_ranking(xb)
        best_match_idx, best_match_reg = self.find_best_ellipse_match(multi_reg, yb_reg, img_wh)
        
        # Classification metrics
        preds = torch.argmax(logits, dim=1)
        self.val_acc.update(preds, yb_cls)
        self.val_f1.update(preds, yb_cls)
        self.val_pr_curve.update(logits, yb_cls)

        # Regression metrics (only on GT ellipses)
        ellipse_mask = yb_cls == 1
        if ellipse_mask.any():
            reg_ellipse = best_match_reg[ellipse_mask]
            yb_reg_ellipse = yb_reg[ellipse_mask]
            img_wh_ellipse = img_wh[ellipse_mask]

            # Center error
            center_err = center_px_error(reg_ellipse, yb_reg_ellipse, img_wh_ellipse)
            self.val_center_px.update(center_err)

            # Axes relative error
            pred_axes = torch.exp(reg_ellipse[:, 2:4])  # log(a), log(b) -> a, b
            gt_axes = torch.exp(yb_reg_ellipse[:, 2:4])
            axes_rel_a = torch.abs(pred_axes[:, 0] - gt_axes[:, 0]) / gt_axes[:, 0]
            axes_rel_b = torch.abs(pred_axes[:, 1] - gt_axes[:, 1]) / gt_axes[:, 1]
            self.val_axes_rel_a.update(axes_rel_a.mean())
            self.val_axes_rel_b.update(axes_rel_b.mean())

            # Angle error (using 180° symmetric version)
            pred_sin, pred_cos = reg_ellipse[:, 4], reg_ellipse[:, 5]
            gt_sin, gt_cos = yb_reg_ellipse[:, 4], yb_reg_ellipse[:, 5]
            angle_err = angle_mae_deg180(pred_sin, pred_cos, gt_sin, gt_cos)
            self.val_angle_deg.update(angle_err)

        # Update comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics.update(
                logits=logits,
                reg_predictions=reg,  # Use the selected best ellipse
                targets_cls=yb_cls,
                targets_reg=yb_reg,
                image_wh=img_wh,
                compute_shape_metrics=False  # Skip expensive shape metrics during training
            )

        # Log validation metrics
        self.log("val/acc", self.val_acc.compute(), prog_bar=True)
        self.log("val/f1", self.val_f1.compute(), prog_bar=True)

    def on_validation_epoch_end(self):
        # Log epoch-aggregated metrics
        self.log("val/acc", self.val_acc.compute(), prog_bar=True)
        self.log("val/f1", self.val_f1.compute(), prog_bar=True)
        
        # Log PR curve for validation
        precision, recall, thresholds = self.val_pr_curve.compute()
        
        # Log PR curve for each class (line=0, ellipse=1)
        for class_idx in range(2):
            class_name = "line" if class_idx == 0 else "ellipse"
            if self.logger is not None:
                self.logger.experiment.add_pr_curve(
                    f"val/pr_curve_{class_name}",
                    recall[class_idx],
                    precision[class_idx],
                    global_step=self.current_epoch
                )
        
        self.val_acc.reset()
        self.val_f1.reset()
        self.val_pr_curve.reset()

        self.log("val/center_px", self.val_center_px.compute())
        self.log("val/a_rel", self.val_axes_rel_a.compute())
        self.log("val/b_rel", self.val_axes_rel_b.compute())
        self.log("val/angle_deg", self.val_angle_deg.compute())
        self.val_center_px.reset()
        self.val_axes_rel_a.reset()
        self.val_axes_rel_b.reset()
        self.val_angle_deg.reset()

        # Log comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            comprehensive_results = self.comprehensive_metrics.compute_metrics()
            
            # Log classification metrics
            cls_metrics = comprehensive_results['classification']
            self.log("val/balanced_acc", cls_metrics['balanced_accuracy'], prog_bar=True)
            self.log("val/precision_macro", cls_metrics['precision_macro'])
            self.log("val/recall_macro", cls_metrics['recall_macro'])
            self.log("val/f1_macro", cls_metrics['f1_macro'])
            self.log("val/pr_auc", cls_metrics['pr_auc'])
            
            # Log per-class metrics
            self.log("val/precision_line", cls_metrics['precision_per_class']['line'])
            self.log("val/precision_ellipse", cls_metrics['precision_per_class']['ellipse'])
            self.log("val/recall_line", cls_metrics['recall_per_class']['line'])
            self.log("val/recall_ellipse", cls_metrics['recall_per_class']['ellipse'])
            
            # Log regression metrics if available
            if comprehensive_results['regression']['center_mae_px'] > 0:
                reg_metrics = comprehensive_results['regression']
                self.log("val/center_mae_px", reg_metrics['center_mae_px'])
                self.log("val/normalized_center_mae", reg_metrics['normalized_center_mae'])
                self.log("val/axes_a_rel_error_pct", reg_metrics['axes_a_rel_error_pct'])
                self.log("val/axes_b_rel_error_pct", reg_metrics['axes_b_rel_error_pct'])
                self.log("val/axes_rel_error_mean_pct", reg_metrics['axes_rel_error_mean_pct'])
                self.log("val/angle_mae_deg", reg_metrics['angle_mae_deg'])
                self.log("val/angle_mae_deg_regular", reg_metrics['angle_mae_deg_regular_ellipses'])
                self.log("val/angle_mae_deg_almost_circles", reg_metrics['angle_mae_deg_almost_circles'])
            
            # Reset comprehensive metrics for next epoch
            self.comprehensive_metrics.reset()

    def test_step(self, batch, batch_idx):
        """
        Test step - identical to validation step but with comprehensive metrics including shape overlap.
        Used for final evaluation with all detailed metrics.
        """
        xb, yb_cls, yb_reg, img_wh = batch  # img_wh: (B,2) [w,h]
        
        # Forward pass
        logits, reg = self.net(xb)
        
        # Find best matching ellipse for test metrics
        _, multi_reg, _, _ = self.net.forward_with_ranking(xb)
        best_match_idx, best_match_reg = self.find_best_ellipse_match(multi_reg, yb_reg, img_wh)

        # Update comprehensive metrics with shape overlap for test
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics.update(
                logits=logits,
                reg_predictions=reg,  # Use the selected best ellipse
                targets_cls=yb_cls,
                targets_reg=yb_reg,
                image_wh=img_wh,
                compute_shape_metrics=True  # Enable shape metrics for test
            )

        # Log test metrics (but no TensorBoard logging)
        self.log_dict({
            "test/loss": 0.0,  # Placeholder since we don't compute loss in test
            "test/ce": 0.0,
            "test/reg_loss": 0.0,
            "test/center_loss": 0.0,
            "test/axes_loss": 0.0,
            "test/angle_loss": 0.0,
        }, on_step=False, on_epoch=True, prog_bar=True, logger=False)

    def on_test_epoch_end(self):
        """
        Test epoch end - computes and logs comprehensive test metrics without TensorBoard logging.
        """
        if self.use_comprehensive_metrics:
            comprehensive_results = self.comprehensive_metrics.compute_metrics()
            
            # Log classification metrics (no TensorBoard logging)
            cls_metrics = comprehensive_results['classification']
            self.log("test/accuracy", cls_metrics['accuracy'], prog_bar=True, logger=False)
            self.log("test/balanced_acc", cls_metrics['balanced_accuracy'], prog_bar=True, logger=False)
            self.log("test/precision_macro", cls_metrics['precision_macro'], prog_bar=True, logger=False)
            self.log("test/recall_macro", cls_metrics['recall_macro'], prog_bar=True, logger=False)
            self.log("test/f1_macro", cls_metrics['f1_macro'], prog_bar=True, logger=False)
            self.log("test/pr_auc", cls_metrics['pr_auc'], prog_bar=True, logger=False)
            
            # Log per-class metrics
            self.log("test/precision_line", cls_metrics['precision_per_class']['line'], logger=False)
            self.log("test/precision_ellipse", cls_metrics['precision_per_class']['ellipse'], logger=False)
            self.log("test/recall_line", cls_metrics['recall_per_class']['line'], logger=False)
            self.log("test/recall_ellipse", cls_metrics['recall_per_class']['ellipse'], logger=False)
            
            # Log regression metrics if available
            if comprehensive_results['regression']['center_mae_px'] > 0:
                reg_metrics = comprehensive_results['regression']
                self.log("test/center_mae_px", reg_metrics['center_mae_px'], prog_bar=True, logger=False)
                self.log("test/normalized_center_mae", reg_metrics['normalized_center_mae'], logger=False)
                self.log("test/axes_a_rel_error_pct", reg_metrics['axes_a_rel_error_pct'], logger=False)
                self.log("test/axes_b_rel_error_pct", reg_metrics['axes_b_rel_error_pct'], logger=False)
                self.log("test/axes_rel_error_mean_pct", reg_metrics['axes_rel_error_mean_pct'], logger=False)
                self.log("test/angle_mae_deg", reg_metrics['angle_mae_deg'], prog_bar=True, logger=False)
                self.log("test/angle_mae_deg_regular", reg_metrics['angle_mae_deg_regular_ellipses'], logger=False)
                self.log("test/angle_mae_deg_almost_circles", reg_metrics['angle_mae_deg_almost_circles'], logger=False)
            
            # Log shape overlap metrics if available
            if comprehensive_results.get('shape_overlap') and comprehensive_results['shape_overlap']['mask_iou_mean'] > 0:
                shape_metrics = comprehensive_results['shape_overlap']
                self.log("test/mask_iou_mean", shape_metrics['mask_iou_mean'], prog_bar=True, logger=False)
                self.log("test/mask_dice_mean", shape_metrics['mask_dice_mean'], prog_bar=True, logger=False)
            
            # Log contour geometry metrics if available
            if comprehensive_results.get('contour_geometry') and comprehensive_results['contour_geometry']['chamfer_distance_mean'] > 0:
                contour_metrics = comprehensive_results['contour_geometry']
                self.log("test/chamfer_distance_mean", contour_metrics['chamfer_distance_mean'], prog_bar=True, logger=False)
            
            # Reset comprehensive metrics
            self.comprehensive_metrics.reset()

    def get_comprehensive_metrics(self) -> Dict:
        """
        Get comprehensive metrics results.
        
        Returns:
            Dictionary containing all comprehensive metrics
        """
        if self.use_comprehensive_metrics:
            return self.comprehensive_metrics.compute_metrics()
        else:
            return {}

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        return [optimizer], [scheduler]