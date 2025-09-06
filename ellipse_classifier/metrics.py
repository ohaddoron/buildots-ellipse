# ellipse_classifier/metrics.py
import math
import torch

def angle_mae_deg(pred_sin: torch.Tensor, pred_cos: torch.Tensor,
                  gt_sin: torch.Tensor, gt_cos: torch.Tensor) -> torch.Tensor:
    """
    Mean absolute angular error in degrees (wrap at 360°, no 180° symmetry).
    """
    pred_theta = torch.atan2(pred_sin, pred_cos)
    gt_theta   = torch.atan2(gt_sin,  gt_cos)
    d = torch.remainder(pred_theta - gt_theta + math.pi, 2*math.pi) - math.pi
    return d.abs().mean() * 180.0 / math.pi


def angle_mae_deg180(pred_sin: torch.Tensor, pred_cos: torch.Tensor,
                     gt_sin: torch.Tensor, gt_cos: torch.Tensor) -> torch.Tensor:
    """
    Mean absolute angular error in degrees with 180° symmetry (ellipse orientation).
    Uses double-angle trick so θ and θ+π are equivalent.
    """
    # double-angle components
    ps2 = 2 * pred_sin * pred_cos
    pc2 = pred_cos * pred_cos - pred_sin * pred_sin
    gs2 = 2 * gt_sin * gt_cos
    gc2 = gt_cos * gt_cos - gt_sin * gt_sin

    pred2 = torch.atan2(ps2, pc2)
    gt2 = torch.atan2(gs2, gc2)
    d2 = torch.remainder(pred2 - gt2 + math.pi, 2 * math.pi) - math.pi
    # map back to degrees (divide by 2)
    return (d2.abs().mean() * 180.0 / math.pi) / 2.0

def center_px_error(pred_xy_norm: torch.Tensor, gt_xy_norm: torch.Tensor,
                    img_wh: torch.Tensor) -> torch.Tensor:
    """
    pred_xy_norm, gt_xy_norm: (B,2) in [-1,1]
    img_wh: (B,2) w,h in pixels
    Returns mean Euclidean error in pixels.
    """
    px = ((pred_xy_norm[:, 0] + 1.0) * 0.5) * img_wh[:, 0]
    py = ((pred_xy_norm[:, 1] + 1.0) * 0.5) * img_wh[:, 1]
    gx = ((gt_xy_norm[:, 0]   + 1.0) * 0.5) * img_wh[:, 0]
    gy = ((gt_xy_norm[:, 1]   + 1.0) * 0.5) * img_wh[:, 1]
    return torch.sqrt((px - gx)**2 + (py - gy)**2).mean()
