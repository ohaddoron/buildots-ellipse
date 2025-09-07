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

        # --- image logging tracking
        self._worst_items = []
        self._best_items = []
        self.worst_frac = 0.05  # Log worst 5% of items
        self.best_frac = 0.05   # Log best 5% of items
        self.worst_max_log = 8  # Maximum number of worst items to log
        self.best_max_log = 8   # Maximum number of best items to log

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
        
        # Collect items for image logging (only for ellipse samples)
        if 'reg_pred' in pred_dict and 'reg_target' in pred_dict:
            xb, yb_cls, yb_reg, img_wh = batch
            reg_pred = pred_dict['reg_pred']
            reg_target = pred_dict['reg_target']
            
            # Only collect ellipse samples (where yb_cls == 1)
            ellipse_mask = (yb_cls == 1)
            if ellipse_mask.sum() > 0:
                sel_imgs = xb[ellipse_mask]
                sel_pred = reg_pred[ellipse_mask]
                sel_tgt = reg_target[ellipse_mask]
                sel_wh = img_wh[ellipse_mask]
                
                # Compute soft Dice score for each sample
                from ellipse_classifier.multi_ellipse_model import soft_dice_loss, create_ellipse_mask
                
                for i in range(sel_pred.shape[0]):
                    # Create masks for predicted and ground truth ellipses
                    pred_mask = create_ellipse_mask(sel_pred[i:i+1], device=sel_pred.device)[0]  # [H, W]
                    gt_mask = create_ellipse_mask(sel_tgt[i:i+1], device=sel_pred.device)[0]  # [H, W]
                    
                    # Compute soft Dice loss (lower is better)
                    dice_loss = soft_dice_loss(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0))
                    dice_score = 1.0 - dice_loss.item()  # Convert to score (higher is better)
                    
                    item = {
                        "dice_score": dice_score,  # Higher is better
                        "dice_loss": dice_loss.item(),  # Lower is better
                        "img": sel_imgs[i].detach().cpu(),  # (C,H,W) in [0,1]
                        "pred": sel_pred[i].detach().cpu(),  # (6,)
                        "tgt": sel_tgt[i].detach().cpu(),  # (6,)
                        "wh": sel_wh[i].detach().cpu(),  # (2,)
                    }
                    self._worst_items.append(item)
                    self._best_items.append(item)
        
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
        # Process worst items (lowest dice score)
        worst_items = self._worst_items
        if len(worst_items) > 0:
            worst_items.sort(key=lambda d: d["dice_score"], reverse=False)  # Sort by dice score ascending
            k_worst = max(1, int(len(worst_items) * self.worst_frac))
            k_worst = min(k_worst, self.worst_max_log)
            worst_picked = worst_items[:k_worst]

            # Create two different types of collages for worst items
            worst_ellipse_canvas_rendered = []
            worst_original_images_rendered = []

            for it in worst_picked:
                # Create blank canvas with ellipses drawn
                canvas_img = self._draw_ellipses_on_blank_canvas(it["pred"], it["tgt"], it["wh"])
                cv2.putText(canvas_img, f"dice={it['dice_score']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                worst_ellipse_canvas_rendered.append(torch.from_numpy(canvas_img).permute(2, 0, 1).float() / 255.0)

                # Get original image without any ellipses
                original_img = self._get_original_image(it["img"])
                cv2.putText(original_img, f"dice={it['dice_score']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                worst_original_images_rendered.append(torch.from_numpy(original_img).permute(2, 0, 1).float() / 255.0)

            # Create separate grids for worst items
            worst_ellipse_grid = make_grid(worst_ellipse_canvas_rendered, nrow=min(4, k_worst), padding=4)
            worst_original_grid = make_grid(worst_original_images_rendered, nrow=min(4, k_worst), padding=4)

            self.logger.experiment.add_image("val/worst5pct_ellipse_canvas", worst_ellipse_grid,
                                             global_step=self.current_epoch)
            self.logger.experiment.add_image("val/worst5pct_original_images", worst_original_grid,
                                             global_step=self.current_epoch)

        # Process best items (highest dice score)
        best_items = self._best_items
        if len(best_items) > 0:
            best_items.sort(key=lambda d: d["dice_score"], reverse=True)  # Sort by dice score descending
            k_best = max(1, int(len(best_items) * self.best_frac))
            k_best = min(k_best, self.best_max_log)
            best_picked = best_items[:k_best]

            # Create two different types of collages for best items
            best_ellipse_canvas_rendered = []
            best_original_images_rendered = []

            for it in best_picked:
                # Create blank canvas with ellipses drawn
                canvas_img = self._draw_ellipses_on_blank_canvas(it["pred"], it["tgt"], it["wh"])
                cv2.putText(canvas_img, f"dice={it['dice_score']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                best_ellipse_canvas_rendered.append(torch.from_numpy(canvas_img).permute(2, 0, 1).float() / 255.0)

                # Get original image without any ellipses
                original_img = self._get_original_image(it["img"])
                cv2.putText(original_img, f"dice={it['dice_score']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                best_original_images_rendered.append(torch.from_numpy(original_img).permute(2, 0, 1).float() / 255.0)

            # Create separate grids for best items
            best_ellipse_grid = make_grid(best_ellipse_canvas_rendered, nrow=min(4, k_best), padding=4)
            best_original_grid = make_grid(best_original_images_rendered, nrow=min(4, k_best), padding=4)

            self.logger.experiment.add_image("val/best5pct_ellipse_canvas", best_ellipse_grid,
                                             global_step=self.current_epoch)
            self.logger.experiment.add_image("val/best5pct_original_images", best_original_grid,
                                             global_step=self.current_epoch)

        # Reset for next epoch
        self._worst_items = []
        self._best_items = []

    def _draw_ellipses_on_blank_canvas(self, pred_reg, tgt_reg, wh, canvas_size=224):
        """Draw ellipses on blank canvas with proper scaling"""
        W, H = int(wh[0].item()), int(wh[1].item())

        def denorm_xy(xn, yn):
            # normalize_params uses center_mode="01" by default, so coordinates are in [0,1]
            # Convert from [0,1] normalized coordinates back to pixel coordinates
            cx = float(xn * W)
            cy = float(yn * H)
            return cx, cy

        def axes_pix(la, lb):  # exp(log a/b) - convert from log-space back to pixel values
            # la = log(a/W), lb = log(b/H), so exp(la) = a/W, exp(lb) = b/H
            # To get actual pixel values: a = exp(la) * W, b = exp(lb) * H
            a_norm = float(torch.exp(la).item())  # a/W
            b_norm = float(torch.exp(lb).item())  # b/H
            a_pix = a_norm * W  # Convert to actual pixels
            b_pix = b_norm * H  # Convert to actual pixels
            return a_pix, b_pix

        def deg_from_sc(s, c):
            # Model outputs sin(2θ) and cos(2θ), so we need to divide by 2
            angle_rad = torch.atan2(s, c).item() / 2.0
            return float(angle_rad * (180.0 / math.pi))

        # pred
        pcx, pcy = denorm_xy(pred_reg[0], pred_reg[1])
        pa, pb = axes_pix(pred_reg[2], pred_reg[3])
        pang = deg_from_sc(pred_reg[4], pred_reg[5])
        # gt
        gcx, gcy = denorm_xy(tgt_reg[0], tgt_reg[1])
        ga, gb = axes_pix(tgt_reg[2], tgt_reg[3])
        gang = deg_from_sc(tgt_reg[4], tgt_reg[5])

        # Create blank canvas
        canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)

        # Scale coordinates to canvas size
        scale_x = canvas_size / W
        scale_y = canvas_size / H

        # Scale ellipse parameters
        pcx_scaled = pcx * scale_x
        pcy_scaled = pcy * scale_y
        pa_scaled = pa * scale_x
        pb_scaled = pb * scale_y

        gcx_scaled = gcx * scale_x
        gcy_scaled = gcy * scale_y
        ga_scaled = ga * scale_x
        gb_scaled = gb * scale_y

        # Draw both ellipses on the same canvas
        cv2.ellipse(canvas, (int(gcx_scaled), int(gcy_scaled)), (int(ga_scaled), int(gb_scaled)), gang, 0, 360,
                    (0, 255, 0), 2, cv2.LINE_AA)
        cv2.ellipse(canvas, (int(pcx_scaled), int(pcy_scaled)), (int(pa_scaled), int(pb_scaled)), pang, 0, 360,
                    (255, 0, 0), 2, cv2.LINE_AA)

        return canvas

    def _get_original_image(self, img_t):
        """Get the original image without any ellipses drawn"""
        return (img_t.clamp(0, 1).mul(255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)).copy()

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