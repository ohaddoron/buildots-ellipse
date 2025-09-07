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
# local imports

from ellipse_classifier.model import EllipseNet
from ellipse_classifier.losses import total_loss
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecisionRecallCurve
from torchmetrics import MeanMetric

from ellipse_classifier.metrics import (
    angle_mae_deg, angle_mae_deg180, center_px_error
)
from ellipse_classifier.comprehensive_metrics import ComprehensiveEllipseMetrics


class EllipseLitModule(pl.LightningModule):
    def __init__(self,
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
                 pretrained_backbone: bool = True,
                 # Additional loss parameters
                 use_huber: bool = False,
                 huber_delta: float = 1.0,
                 eps: float = 1e-8):
        super().__init__()
        self.save_hyperparameters()
        self.net = EllipseNet(pretrained=pretrained_backbone)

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
        self.use_comprehensive_metrics = True  # Flag to enable/disable comprehensive metrics

        self._worst_items = []
        self._best_items = []
        self.worst_frac = 0.05  # worst 5%
        self.best_frac = 0.05  # best 5%
        self.worst_max_log = 64  # cap logged images
        self.best_max_log = 64  # cap logged images

    def forward(self, x):
        return self.net(x)

    def get_angle_warmup_factor(self):
        """Compute angle warmup factor based on current epoch."""
        if self.hparams.training_phase == "phase1":
            return 0.0
        elif self.hparams.training_phase == "phase2":
            if self.hparams.angle_warmup_epochs <= 0:
                return 1.0
            # Linear warmup from 0 to 1 over warmup_epochs
            warmup_progress = min(self.current_epoch / self.hparams.angle_warmup_epochs, 1.0)
            return warmup_progress
        else:
            return 1.0

    def training_step(self, batch, batch_idx):
        xb, yb_cls, yb_reg, _ = batch
        logits, reg = self.net(xb)
        loss, ce, reg_loss, center_loss, axes_loss, angle_loss = total_loss(
            logits, reg, yb_cls, yb_reg,
            lambda_reg=self.hparams.lambda_reg,
            w_center=self.hparams.w_center,
            w_axes=self.hparams.w_axes,
            w_angle=self.hparams.w_angle,
            circularity_weight=self.hparams.circularity_weight,
            min_circularity_weight=self.hparams.min_circularity_weight,
            training_phase=self.hparams.training_phase,
            angle_warmup_factor=self.get_angle_warmup_factor(),
            circularity_threshold=self.hparams.circularity_threshold,
            use_huber=self.hparams.use_huber,
            huber_delta=self.hparams.huber_delta,
            eps=self.hparams.eps,
            centers_mode="01",  # Match normalize_params center_mode="01"
            angles_mode="double",  # Match normalize_params sin(2θ), cos(2θ)
        )
        preds = torch.argmax(logits, dim=1)
        self.train_acc.update(preds, yb_cls)
        self.train_f1.update(preds, yb_cls)
        self.train_pr_curve.update(logits, yb_cls)

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/ce", ce, on_step=True, on_epoch=True)
        self.log("train/reg_loss", reg_loss, on_step=True, on_epoch=True)
        self.log("train/center_loss", center_loss, on_step=True, on_epoch=True)
        self.log("train/axes_loss", axes_loss, on_step=True, on_epoch=True)
        self.log("train/angle_loss", angle_loss, on_step=True, on_epoch=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)

        # Log phase information
        self.log("train/phase", 1.0 if self.hparams.training_phase == "phase1" else 2.0, on_step=False, on_epoch=True)
        self.log("train/angle_warmup_factor", self.get_angle_warmup_factor(), on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        """Log training epoch metrics including PR curve."""
        # Log PR curve for training
        precision, recall, thresholds = self.train_pr_curve.compute()
        
        # Log PR curve for each class (line=0, ellipse=1)
        for class_idx in range(2):
            class_name = "line" if class_idx == 0 else "ellipse"
            self.logger.experiment.add_pr_curve(
                f"train/pr_curve_{class_name}",
                recall[class_idx],
                precision[class_idx],
                global_step=self.current_epoch
            )
        
        # Reset metrics for next epoch
        self.train_pr_curve.reset()


    @staticmethod
    def regression_loss_per_sample(pred, target, mask, w_center=1.0, w_axes=1.0, w_angle=0.5):
        # pred/target: (B,6); mask: (B,) bool or float
        px, py, pa, pb, psin, pcos = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3], pred[:, 4], pred[:, 5]
        tx, ty, ta, tb, tsin, tcos = target[:, 0], target[:, 1], target[:, 2], target[:, 3], target[:, 4], target[:, 5]

        center = (px - tx) ** 2 + (py - ty) ** 2
        axes = (pa - ta) ** 2 + (pb - tb) ** 2

        # direction-invariant orientation via double-angle
        cos_sim = psin * tsin + pcos * tcos  # cos(Δθ)
        cos2 = 2 * cos_sim.pow(2) - 1  # cos(2Δθ)
        angle = 1.0 - cos2.clamp(-1, 1)  # 0 (best at 0°/180°) … 2 (worst at 90°)

        reg = w_center * center + w_axes * axes + w_angle * angle

        if mask.dtype != torch.float32:
            mask = mask.float()
        return reg * mask  # (B,)

    def validation_step(self, batch, batch_idx):
        xb, yb_cls, yb_reg, img_wh = batch  # img_wh: (B,2) [w,h]
        logits, reg = self.net(xb)
        loss, ce, reg_loss, center_loss, axes_loss, angle_loss = total_loss(
            logits, reg, yb_cls, yb_reg,
            lambda_reg=self.hparams.lambda_reg,
            w_center=self.hparams.w_center,
            w_axes=self.hparams.w_axes,
            w_angle=self.hparams.w_angle,
            circularity_weight=self.hparams.circularity_weight,
            min_circularity_weight=self.hparams.min_circularity_weight,
            training_phase=self.hparams.training_phase,
            angle_warmup_factor=self.get_angle_warmup_factor(),
            circularity_threshold=self.hparams.circularity_threshold,
            use_huber=self.hparams.use_huber,
            huber_delta=self.hparams.huber_delta,
            eps=self.hparams.eps,
            centers_mode="01",  # Match normalize_params center_mode="01"
            angles_mode="double",  # Match normalize_params sin(2θ), cos(2θ)
        )

        preds = torch.argmax(logits, dim=1)
        self.val_acc.update(preds, yb_cls)
        self.val_f1.update(preds, yb_cls)
        self.val_pr_curve.update(logits, yb_cls)

        # — regression metrics on GT ellipses only
        mask = (yb_cls == 1)
        if mask.any():
            # center pixel error
            px = ((reg[:, 0] + 1) * 0.5) * img_wh[:, 0]
            py = ((reg[:, 1] + 1) * 0.5) * img_wh[:, 1]
            gx = ((yb_reg[:, 0] + 1) * 0.5) * img_wh[:, 0]
            gy = ((yb_reg[:, 1] + 1) * 0.5) * img_wh[:, 1]
            center_px = torch.sqrt((px - gx) ** 2 + (py - gy) ** 2).mean()

            # axes relative error (pred in log-space)
            pa = torch.exp(reg[:, 2])
            pb = torch.exp(reg[:, 3])
            ga = torch.exp(yb_reg[:, 2])
            gb = torch.exp(yb_reg[:, 3])
            a_rel = (pa - ga).abs() / ga.clamp_min(1e-6)
            b_rel = (pb - gb).abs() / gb.clamp_min(1e-6)

            # angle MAE (deg)
            ang = angle_mae_deg180(reg[:, 4], reg[:, 5], yb_reg[:, 4], yb_reg[:, 5])

            self.val_center_px.update(center_px)
            self.val_axes_rel_a.update(a_rel.mean())
            self.val_axes_rel_b.update(b_rel.mean())
            self.val_angle_deg.update(ang)

        # Update comprehensive metrics if enabled
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics.update(
                logits=logits,
                reg_predictions=reg,
                targets_cls=yb_cls,
                targets_reg=yb_reg,
                image_wh=img_wh,
                compute_shape_metrics=False  # Skip expensive shape metrics during training
            )

        # log losses each step (averaged by Lightning over epoch)
        self.log_dict({
            "val/loss": loss,
            "val/ce": ce,
            "val/reg_loss": reg_loss,
            "val/center_loss": center_loss,
            "val/axes_loss": axes_loss,
            "val/angle_loss": angle_loss,
        }, on_step=False, on_epoch=True, prog_bar=False)

        with torch.no_grad():
            mask = (yb_cls == 1)
            if mask.any():
                per = self.regression_loss_per_sample(
                    reg, yb_reg, mask,
                    w_center=self.hparams.w_center,
                    w_axes=self.hparams.w_axes,
                    w_angle=self.hparams.w_angle,
                )  # (B,)
                sel_loss = per[mask]
                sel_imgs = xb[mask]
                sel_pred = reg[mask]
                sel_tgt = yb_reg[mask]
                sel_wh = img_wh[mask]

                for i in range(sel_loss.shape[0]):
                    item = {
                        "loss": float(sel_loss[i].cpu().item()),
                        "img": sel_imgs[i].detach().cpu(),  # (C,H,W) in [0,1]
                        "pred": sel_pred[i].detach().cpu(),  # (6,)
                        "tgt": sel_tgt[i].detach().cpu(),  # (6,)
                        "wh": sel_wh[i].detach().cpu(),  # (2,)
                    }
                    self._worst_items.append(item)
                    self._best_items.append(item)

    def on_validation_epoch_end(self):
        # Log epoch-aggregated metrics
        self.log("val/acc", self.val_acc.compute(), prog_bar=True)
        self.log("val/f1", self.val_f1.compute(), prog_bar=True)
        
        # Log PR curve for validation
        precision, recall, thresholds = self.val_pr_curve.compute()
        
        # Log PR curve for each class (line=0, ellipse=1)
        for class_idx in range(2):
            class_name = "line" if class_idx == 0 else "ellipse"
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

        # Process worst items (highest loss)
        worst_items = self._worst_items
        if len(worst_items) > 0:
            worst_items.sort(key=lambda d: d["loss"], reverse=True)
            k_worst = max(1, int(len(worst_items) * self.worst_frac))
            k_worst = min(k_worst, self.worst_max_log)
            worst_picked = worst_items[:k_worst]

            # Create two different types of collages for worst items
            worst_ellipse_canvas_rendered = []
            worst_original_images_rendered = []

            for it in worst_picked:
                # Create blank canvas with ellipses drawn
                canvas_img = self._draw_ellipses_on_blank_canvas(it["pred"], it["tgt"], it["wh"])
                cv2.putText(canvas_img, f"reg={it['loss']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                worst_ellipse_canvas_rendered.append(torch.from_numpy(canvas_img).permute(2, 0, 1).float() / 255.0)

                # Get original image without any ellipses
                original_img = self._get_original_image(it["img"])
                cv2.putText(original_img, f"reg={it['loss']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                worst_original_images_rendered.append(torch.from_numpy(original_img).permute(2, 0, 1).float() / 255.0)

            # Create separate grids for worst items
            worst_ellipse_grid = make_grid(worst_ellipse_canvas_rendered, nrow=min(4, k_worst), padding=4)
            worst_original_grid = make_grid(worst_original_images_rendered, nrow=min(4, k_worst), padding=4)

            self.logger.experiment.add_image("val/worst5pct_ellipse_canvas", worst_ellipse_grid,
                                             global_step=self.current_epoch)
            self.logger.experiment.add_image("val/worst5pct_original_images", worst_original_grid,
                                             global_step=self.current_epoch)

        # Process best items (lowest loss)
        best_items = self._best_items
        if len(best_items) > 0:
            best_items.sort(key=lambda d: d["loss"], reverse=False)  # Sort ascending for best
            k_best = max(1, int(len(best_items) * self.best_frac))
            k_best = min(k_best, self.best_max_log)
            best_picked = best_items[:k_best]

            # Create two different types of collages for best items
            best_ellipse_canvas_rendered = []
            best_original_images_rendered = []

            for it in best_picked:
                # Create blank canvas with ellipses drawn
                canvas_img = self._draw_ellipses_on_blank_canvas(it["pred"], it["tgt"], it["wh"])
                cv2.putText(canvas_img, f"reg={it['loss']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                best_ellipse_canvas_rendered.append(torch.from_numpy(canvas_img).permute(2, 0, 1).float() / 255.0)

                # Get original image without any ellipses
                original_img = self._get_original_image(it["img"])
                cv2.putText(original_img, f"reg={it['loss']:.3f}", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                best_original_images_rendered.append(torch.from_numpy(original_img).permute(2, 0, 1).float() / 255.0)

            # Create separate grids for best items
            best_ellipse_grid = make_grid(best_ellipse_canvas_rendered, nrow=min(4, k_best), padding=4)
            best_original_grid = make_grid(best_original_images_rendered, nrow=min(4, k_best), padding=4)

            self.logger.experiment.add_image("val/best5pct_ellipse_canvas", best_ellipse_grid,
                                             global_step=self.current_epoch)
            self.logger.experiment.add_image("val/best5pct_original_images", best_original_grid,
                                             global_step=self.current_epoch)

        # reset for next epoch
        self._worst_items = []
        self._best_items = []

    def test_step(self, batch, batch_idx):
        """
        Test step - identical to validation step but with comprehensive metrics including shape overlap.
        Used for final evaluation with all detailed metrics.
        """
        xb, yb_cls, yb_reg, img_wh = batch  # img_wh: (B,2) [w,h]
        logits, reg = self.net(xb)
        loss, ce, reg_loss, center_loss, axes_loss, angle_loss = total_loss(
            logits, reg, yb_cls, yb_reg,
            lambda_reg=self.hparams.lambda_reg,
            w_center=self.hparams.w_center,
            w_axes=self.hparams.w_axes,
            w_angle=self.hparams.w_angle,
            circularity_weight=self.hparams.circularity_weight,
            min_circularity_weight=self.hparams.min_circularity_weight,
            training_phase=self.hparams.training_phase,
            angle_warmup_factor=self.get_angle_warmup_factor(),
            circularity_threshold=self.hparams.circularity_threshold,
            use_huber=self.hparams.use_huber,
            huber_delta=self.hparams.huber_delta,
            eps=self.hparams.eps,
            centers_mode="01",  # Match normalize_params center_mode="01"
            angles_mode="double",  # Match normalize_params sin(2θ), cos(2θ)
        )

        # Update comprehensive metrics with shape overlap for test
        if self.use_comprehensive_metrics:
            self.comprehensive_metrics.update(
                logits=logits,
                reg_predictions=reg,
                targets_cls=yb_cls,
                targets_reg=yb_reg,
                image_wh=img_wh,
                compute_shape_metrics=True  # Enable shape metrics for test
            )

        # Log test metrics (but no TensorBoard logging)
        self.log_dict({
            "test/loss": loss,
            "test/ce": ce,
            "test/reg_loss": reg_loss,
            "test/center_loss": center_loss,
            "test/axes_loss": axes_loss,
            "test/angle_loss": angle_loss,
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
        opt = AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sched = CosineAnnealingLR(opt, T_max=10)
        return {"optimizer": opt, "lr_scheduler": sched}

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
