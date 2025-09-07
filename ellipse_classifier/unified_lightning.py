import math
from typing import Dict, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import make_grid
import cv2

from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecisionRecallCurve
from torchmetrics import MeanMetric

from ellipse_classifier.metrics import (
    angle_mae_deg, angle_mae_deg180, center_px_error
)
from ellipse_classifier.comprehensive_metrics import ComprehensiveEllipseMetrics


class UnifiedEllipseLitModule(pl.LightningModule):
    """
    Unified PyTorch Lightning module for ellipse detection.
    
    This module provides a common interface for both single and multi-ellipse detection,
    handling all the common functionality like logging, metrics, and training/validation steps.
    The actual network-specific logic is delegated to the network classes themselves.
    """
    
    def __init__(self,
                 network: nn.Module,
                 lr: float = 3e-4,
                 weight_decay: float = 1e-4,
                 lambda_reg: float = 1.0,
                 w_center: float = 1.0,
                 w_axes: float = 1.0,
                 w_angle: float = 1.0,
                 circularity_weight: bool = True,
                 min_circularity_weight: float = 0.1,
                 # Phase training parameters
                 training_phase: str = "phase1",  # "phase1" or "phase2"
                 angle_warmup_epochs: int = 10,  # epochs to warmup angle loss
                 circularity_threshold: float = 0.9,  # τ: ignore angles where min(a,b)/max(a,b) >= τ
                 # Additional loss parameters
                 use_huber: bool = False,
                 huber_delta: float = 1.0,
                 eps: float = 1e-8,
                 # Multi-ellipse specific parameters
                 lambda_ranking: float = 0.5,
                 max_ellipses: int = 3,
                 # Comprehensive metrics
                 use_comprehensive_metrics: bool = True,
                 compute_shape_metrics: bool = True):
        super().__init__()
        self.save_hyperparameters(ignore=['network'])
        
        # Store the network
        self.network = network
        
        # Store hyperparameters as instance attributes for easy access
        self.lr = lr
        self.weight_decay = weight_decay
        self.lambda_reg = lambda_reg
        self.w_center = w_center
        self.w_axes = w_axes
        self.w_angle = w_angle
        self.circularity_weight = circularity_weight
        self.min_circularity_weight = min_circularity_weight
        self.training_phase = training_phase
        self.angle_warmup_epochs = angle_warmup_epochs
        self.circularity_threshold = circularity_threshold
        self.use_huber = use_huber
        self.huber_delta = huber_delta
        self.eps = eps
        self.lambda_ranking = lambda_ranking
        self.max_ellipses = max_ellipses
        self.use_comprehensive_metrics = use_comprehensive_metrics
        self.compute_shape_metrics = compute_shape_metrics

        # --- classification metrics (2 classes: line=0, ellipse=1)
        self.train_acc = MulticlassAccuracy(num_classes=2)
        self.train_f1 = MulticlassF1Score(num_classes=2, average="macro")
        self.train_pr_curve = MulticlassPrecisionRecallCurve(num_classes=2)
        
        self.val_acc = MulticlassAccuracy(num_classes=2)
        self.val_f1 = MulticlassF1Score(num_classes=2, average="macro")
        self.val_pr_curve = MulticlassPrecisionRecallCurve(num_classes=2)
        
        self.test_acc = MulticlassAccuracy(num_classes=2)
        self.test_f1 = MulticlassF1Score(num_classes=2, average="macro")
        self.test_pr_curve = MulticlassPrecisionRecallCurve(num_classes=2)

        # --- regression metrics
        self.train_center_error = MeanMetric()
        self.train_angle_error = MeanMetric()
        self.train_axis_a_error = MeanMetric()
        self.train_axis_b_error = MeanMetric()
        
        self.val_center_error = MeanMetric()
        self.val_angle_error = MeanMetric()
        self.val_axis_a_error = MeanMetric()
        self.val_axis_b_error = MeanMetric()
        
        self.test_center_error = MeanMetric()
        self.test_angle_error = MeanMetric()
        self.test_axis_a_error = MeanMetric()
        self.test_axis_b_error = MeanMetric()

        # --- comprehensive metrics
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics = ComprehensiveEllipseMetrics()

    def forward(self, x):
        """Forward pass through the network."""
        return self.network(x)

    def get_angle_warmup_factor(self) -> float:
        """Get angle warmup factor based on current epoch."""
        if self.training_phase == "phase1":
            return 0.0
        elif self.training_phase == "phase2":
            if self.angle_warmup_epochs > 0:
                return min(1.0, self.current_epoch / self.angle_warmup_epochs)
            else:
                return 1.0
        else:
            return 1.0

    def _flatten_metrics_dict(self, metrics_dict, prefix=""):
        """Flatten nested metrics dictionary for logging."""
        flattened = {}
        for key, value in metrics_dict.items():
            if isinstance(value, dict):
                # Recursively flatten nested dictionaries
                nested = self._flatten_metrics_dict(value, f"{prefix}{key}_")
                flattened.update(nested)
            elif isinstance(value, (list, tuple, np.ndarray)):
                # Skip non-scalar collections that can't be logged
                # These are typically confusion matrices or other complex structures
                continue
            else:
                # Convert tensors to scalars
                if isinstance(value, torch.Tensor):
                    value = value.item()
                # Only log scalar values
                if isinstance(value, (int, float, bool)):
                    flattened[f"{prefix}{key}"] = value
        return flattened

    def training_step(self, batch, batch_idx):
        """Training step - delegates to network for loss computation."""
        # Delegate loss computation to the network
        loss_dict = self.network.compute_training_loss(
            batch, 
            self.get_angle_warmup_factor(),
            self.hparams
        )
        
        # Update metrics
        preds = torch.argmax(loss_dict['logits'], dim=1)
        yb_cls = batch[1]  # classification targets
        
        self.train_acc.update(preds, yb_cls)
        self.train_f1.update(preds, yb_cls)
        self.train_pr_curve.update(loss_dict['logits'], yb_cls)
        
        # Update regression metrics if available
        if 'reg_pred' in loss_dict and 'reg_target' in loss_dict:
            self._update_regression_metrics(
                loss_dict['reg_pred'], loss_dict['reg_target'], 
                batch[2], batch[3], 'train'
            )
        
        # Log losses
        self.log("train/loss", loss_dict['total_loss'], on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/ce", loss_dict['ce'], on_step=True, on_epoch=True)
        self.log("train/reg_loss", loss_dict['reg_loss'], on_step=True, on_epoch=True)
        
        # Log additional losses if available
        if 'center_loss' in loss_dict:
            self.log("train/center_loss", loss_dict['center_loss'], on_step=True, on_epoch=True)
        if 'axes_loss' in loss_dict:
            self.log("train/axes_loss", loss_dict['axes_loss'], on_step=True, on_epoch=True)
        if 'angle_loss' in loss_dict:
            self.log("train/angle_loss", loss_dict['angle_loss'], on_step=True, on_epoch=True)
        if 'ranking_loss' in loss_dict:
            self.log("train/ranking_loss", loss_dict['ranking_loss'], on_step=True, on_epoch=True)
        
        return loss_dict['total_loss']

    def validation_step(self, batch, batch_idx):
        """Validation step - delegates to network for prediction."""
        # Delegate prediction to the network
        pred_dict = self.network.compute_validation_predictions(batch, self.hparams)
        
        # Update metrics
        preds = torch.argmax(pred_dict['logits'], dim=1)
        yb_cls = batch[1]  # classification targets
        
        self.val_acc.update(preds, yb_cls)
        self.val_f1.update(preds, yb_cls)
        self.val_pr_curve.update(pred_dict['logits'], yb_cls)
        
        # Update regression metrics if available
        if 'reg_pred' in pred_dict and 'reg_target' in pred_dict:
            self._update_regression_metrics(
                pred_dict['reg_pred'], pred_dict['reg_target'], 
                batch[2], batch[3], 'val'
            )
        
        # Update comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics.update(
                pred_dict['logits'], pred_dict['reg_pred'], 
                yb_cls, batch[2], batch[3]
            )
        
        # Log validation metrics
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        
        return pred_dict

    def test_step(self, batch, batch_idx):
        """Test step - delegates to network for prediction."""
        # Delegate prediction to the network
        pred_dict = self.network.compute_validation_predictions(batch, self.hparams)
        
        # Update metrics
        preds = torch.argmax(pred_dict['logits'], dim=1)
        yb_cls = batch[1]  # classification targets
        
        self.test_acc.update(preds, yb_cls)
        self.test_f1.update(preds, yb_cls)
        self.test_pr_curve.update(pred_dict['logits'], yb_cls)
        
        # Update regression metrics if available
        if 'reg_pred' in pred_dict and 'reg_target' in pred_dict:
            self._update_regression_metrics(
                pred_dict['reg_pred'], pred_dict['reg_target'], 
                batch[2], batch[3], 'test'
            )
        
        # Update comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics.update(
                pred_dict['logits'], pred_dict['reg_pred'], 
                yb_cls, batch[2], batch[3]
            )
        
        # Log test metrics
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/f1", self.test_f1, on_step=False, on_epoch=True, prog_bar=True)
        
        return pred_dict

    def _update_regression_metrics(self, reg_pred, reg_target, yb_reg, img_wh, prefix):
        """Update regression metrics for a given prefix (train/val/test)."""
        if reg_pred is None or reg_target is None:
            return
            
        # Only compute metrics for ellipse samples
        ellipse_mask = (yb_reg[:, 0] != -1)  # Assuming -1 indicates no ellipse
        
        if ellipse_mask.sum() > 0:
            reg_pred_ellipse = reg_pred[ellipse_mask]
            reg_target_ellipse = reg_target[ellipse_mask]
            img_wh_ellipse = img_wh[ellipse_mask]
            
            # Center error
            center_err = center_px_error(reg_pred_ellipse, reg_target_ellipse, img_wh_ellipse)
            getattr(self, f"{prefix}_center_error").update(center_err)
            
            # Angle error (180° symmetric)
            pred_sin, pred_cos = reg_pred_ellipse[:, 4], reg_pred_ellipse[:, 5]
            gt_sin, gt_cos = reg_target_ellipse[:, 4], reg_target_ellipse[:, 5]
            angle_err = angle_mae_deg180(pred_sin, pred_cos, gt_sin, gt_cos)
            getattr(self, f"{prefix}_angle_error").update(angle_err)
            
            # Axis errors
            axis_a_err = torch.abs(reg_pred_ellipse[:, 2] - reg_target_ellipse[:, 2]).mean()
            axis_b_err = torch.abs(reg_pred_ellipse[:, 3] - reg_target_ellipse[:, 3]).mean()
            getattr(self, f"{prefix}_axis_a_error").update(axis_a_err)
            getattr(self, f"{prefix}_axis_b_error").update(axis_b_err)

    def on_validation_epoch_end(self):
        """End of validation epoch - log metrics and images."""
        # Log classification metrics
        self.log("val/acc", self.val_acc.compute(), on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1.compute(), on_epoch=True, prog_bar=True)
        
        # Log regression metrics
        self.log("val/center_error", self.val_center_error.compute(), on_epoch=True)
        self.log("val/angle_error", self.val_angle_error.compute(), on_epoch=True)
        self.log("val/axis_a_error", self.val_axis_a_error.compute(), on_epoch=True)
        self.log("val/axis_b_error", self.val_axis_b_error.compute(), on_epoch=True)
        
        # Log comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            comprehensive_metrics = self.comprehensive_metrics.compute_metrics()
            flattened_metrics = self._flatten_metrics_dict(comprehensive_metrics, "val/")
            for key, value in flattened_metrics.items():
                self.log(key, value, on_epoch=True)
        
        # Log PR curve if logger is available
        if self.logger is not None:
            try:
                pr_curve = self.val_pr_curve.compute()
                precision, recall, thresholds = pr_curve
                
                # Log PR curve for ellipse class (class 1)
                self.logger.experiment.add_pr_curve(
                    "val/pr_curve_ellipse", 
                    recall[1], precision[1], 
                    global_step=self.global_step
                )
            except Exception as e:
                print(f"Warning: Could not log PR curve: {e}")
        
        # Log sample images if logger is available
        if self.logger is not None:
            try:
                self._log_sample_images()
            except Exception as e:
                print(f"Warning: Could not log sample images: {e}")

    def on_test_epoch_end(self):
        """End of test epoch - log metrics."""
        # Log classification metrics
        self.log("test/acc", self.test_acc.compute(), on_epoch=True, prog_bar=True)
        self.log("test/f1", self.test_f1.compute(), on_epoch=True, prog_bar=True)
        
        # Log regression metrics
        self.log("test/center_error", self.test_center_error.compute(), on_epoch=True)
        self.log("test/angle_error", self.test_angle_error.compute(), on_epoch=True)
        self.log("test/axis_a_error", self.test_axis_a_error.compute(), on_epoch=True)
        self.log("test/axis_b_error", self.test_axis_b_error.compute(), on_epoch=True)
        
        # Log comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            comprehensive_metrics = self.comprehensive_metrics.compute_metrics()
            flattened_metrics = self._flatten_metrics_dict(comprehensive_metrics, "test/")
            for key, value in flattened_metrics.items():
                self.log(key, value, on_epoch=True)

    def _log_sample_images(self):
        """Log sample images with predictions."""
        # This would be implemented to log sample images
        # For now, we'll leave it as a placeholder
        pass

    def get_comprehensive_metrics(self):
        """Get comprehensive metrics for evaluation."""
        if self.use_comprehensive_metrics:
            return self.comprehensive_metrics.compute_metrics()
        else:
            return {}

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=self.trainer.max_epochs,
            eta_min=self.lr * 0.01
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }