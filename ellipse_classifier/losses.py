from __future__ import annotations
import torch
import torch.nn.functional as F


def _huber(x, delta: float = 1.0):
    ax = x.abs()
    return torch.where(ax <= delta, 0.5 * ax * ax, delta * (ax - 0.5 * delta))

def regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    w_center: float = 1.0,
    w_axes: float = 1.0,
    w_angle: float = 0.5,
    use_huber: bool = False,
    huber_delta: float = 1.0,
    circularity_weight: bool = True,
    min_circularity_weight: float = 0.1,
    eps: float = 1e-8,
    # Phase training controls
    training_phase: str = "phase2",  # "phase1" or "phase2"
    angle_warmup_factor: float = 1.0,  # 0.0 to 1.0 for warmup
    circularity_threshold: float = 0.9,  # τ: ignore angles where min(a,b)/max(a,b) >= τ
):
    """
    pred/target: [..., 6] = (x, y, a, b, sinθ, cosθ)
    mask:       [...], 1 for valid samples included in loss/metrics

    - center loss normalized by object size (max(a,b))
    - axes loss in log-space (scale-invariant, keeps positivity)
    - angle loss: 180°-invariant (1 - cos(2Δθ)) with unit-norm + clamp
    - optional circularity-based weight on angle (more weight for elongated ellipses)
    """
    px, py, pa, pb, psin, pcos = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3], pred[..., 4], pred[..., 5]
    tx, ty, ta, tb, tsin, tcos = target[..., 0], target[..., 1], target[..., 2], target[..., 3], target[..., 4], target[..., 5]

    mask = mask.to(dtype=pred.dtype)
    valid = mask.sum()

    if valid.item() == 0:
        zero = torch.zeros((), dtype=pred.dtype, device=pred.device)
        return zero, zero, zero, zero

    # -------- center (normalize by size) --------
    size = torch.max(ta, tb).clamp_min(eps)   # use target size for scale
    cx = (px - tx) / size
    cy = (py - ty) / size
    if use_huber:
        center = _huber(cx, huber_delta) + _huber(cy, huber_delta)
    else:
        center = cx.pow(2) + cy.pow(2)

    # -------- axes (log-space) --------
    # Model outputs are already in log-space, targets are also in log-space
    # No need for softplus or additional log transformation
    lpa = pa  # Already in log-space
    lpb = pb  # Already in log-space
    lta = ta  # Already in log-space
    ltb = tb  # Already in log-space
    da = lpa - lta
    db = lpb - ltb
    if use_huber:
        axes = _huber(da, huber_delta) + _huber(db, huber_delta)
    else:
        axes = da.pow(2) + db.pow(2)

    # -------- angle (180°-invariant) --------
    # Phase 1: Skip angle loss entirely
    if training_phase == "phase1":
        angle = torch.zeros_like(center)
    else:
        # Phase 2: Compute angle loss with controls
        # Model outputs are already normalized, but targets might not be
        # Normalize targets to ensure unit norm
        tnorm = (tsin**2 + tcos**2).sqrt().clamp_min(eps)
        ts, tc = tsin / tnorm, tcos / tnorm
        
        # Predicted values are already normalized by the model
        cos_sim = (psin * ts + pcos * tc).clamp(-1.0, 1.0)   # true cosine
        angle = 1.0 - (2.0 * cos_sim.pow(2) - 1.0)           # 1 - cos(2Δθ) ∈ [0,2]

        # Apply circularity threshold: ignore near-circles
        # Convert from log-space to get actual axis values for circularity calculation
        ta_exp = torch.exp(ta)
        tb_exp = torch.exp(tb)
        circ = (torch.min(ta_exp, tb_exp) / torch.max(ta_exp, tb_exp).clamp_min(eps))  # ∈(0,1]
        angle_mask = (circ < circularity_threshold).float()  # 1 where we should compute angle loss
        angle = angle * angle_mask

        # Apply angle warmup factor
        angle = angle * angle_warmup_factor

        # Apply circularity-based weighting (by target shape)
        if circularity_weight:
            # higher weight for more elongated ellipses; keep a floor on circles
            angle_w = min_circularity_weight + (1.0 - min_circularity_weight) * (1.0 - circ)  # linear form
            angle = angle * angle_w

    # -------- weighted sum & masked means --------
    reg = w_center * center + w_axes * axes + w_angle * angle

    denom = valid.clamp_min(1.0)
    reg_mean        = (reg * mask).sum()        / denom
    center_loss     = (w_center * center * mask).sum() / denom
    axes_loss       = (w_axes   * axes   * mask).sum() / denom
    angle_loss      = (w_angle  * angle  * mask).sum() / denom

    return reg_mean, center_loss, axes_loss, angle_loss

def regression_loss_v2(
    pred, target, mask,
    *,
    w_center=1.0, w_axes=1.0, w_angle=0.5,
    use_huber=False, huber_delta=1.0,
    circularity_weight=True, min_circularity_weight=0.1,
    eps=1e-8, training_phase="phase2", angle_warmup_factor=1.0,
    circularity_threshold=0.9,
    centers_mode="m11",   # "m11" if centers in [-1,1], "01" if in [0,1]
    angles_mode="double", # "double" if using sin2θ,cos2θ; "single" if sinθ,cosθ
):
    px, py, pla, plb, ps1, pc1 = pred.unbind(-1)   # pla/plb are log-axes
    tx, ty, tla, tlb, ts1, tc1 = target.unbind(-1) # tla/tlb are log-axes
    mask = mask.to(dtype=pred.dtype)
    valid = mask.sum()
    if valid.item() == 0:
        z = pred.new_zeros(())
        return z, z, z, z

    # ---- center loss (use normalized units; optionally scale by normalized size) ----
    # normalized major/minor from logs (dimensionless)
    a_n = torch.exp(tla)      # ~ a / W
    b_n = torch.exp(tlb)      # ~ b / H
    size_n = torch.maximum(a_n, b_n).clamp_min(eps)
    
    # Handle different coordinate systems
    if centers_mode == "m11":
        # Coordinates are in [-1, 1] range
        cx = (px - tx) / size_n
        cy = (py - ty) / size_n
    elif centers_mode == "01":
        # Coordinates are in [0, 1] range
        cx = (px - tx) / size_n
        cy = (py - ty) / size_n
    else:
        raise ValueError(f"Unknown centers_mode: {centers_mode}")
    if use_huber:
        center = _huber(cx, huber_delta) + _huber(cy, huber_delta)
    else:
        center = cx.pow(2) + cy.pow(2)

    # ---- axes loss directly in log space ----
    da = pla - tla
    db = plb - tlb
    if use_huber:
        axes = _huber(da, huber_delta) + _huber(db, huber_delta)
    else:
        axes = da.pow(2) + db.pow(2)

    # ---- angle loss (180° invariant) ----
    if training_phase == "phase1":
        angle = torch.zeros_like(center)
    else:
        if angles_mode == "double":
            # ps1,pc1 = pred_s2,pred_c2 ; ts1,tc1 = gt_s2,gt_c2
            pnorm = (ps1**2 + pc1**2).sqrt().clamp_min(eps)
            ps2, pc2 = ps1/pnorm, pc1/pnorm
            tnorm = (ts1**2 + tc1**2).sqrt().clamp_min(eps)
            gs2, gc2 = ts1/tnorm, tc1/tnorm
            ang_cos = (ps2 * gs2 + pc2 * gc2).clamp(-1.0, 1.0)  # cos(2Δθ)
            angle = 1.0 - ang_cos                               # ∈[0,2]
        else:
            # if you kept sinθ,cosθ in targets
            tnorm = (ts1**2 + tc1**2).sqrt().clamp_min(eps)
            ts, tc = ts1/tnorm, tc1/tnorm
            pnorm = (ps1**2 + pc1**2).sqrt().clamp_min(eps)
            ps, pc = ps1/pnorm, pc1/pnorm
            cos_d = (ps*ts + pc*tc).clamp(-1.0, 1.0)            # cos(Δθ)
            angle = 1.0 - (2.0 * cos_d.pow(2) - 1.0)            # 1 - cos(2Δθ)

        # ignore near-circles + warmup
        circ = torch.minimum(a_n, b_n) / torch.maximum(a_n, b_n).clamp_min(eps)
        angle = angle * (circ < circularity_threshold).float() * angle_warmup_factor

        if circularity_weight:
            angle_w = min_circularity_weight + (1.0 - min_circularity_weight) * (1.0 - circ)
            angle = angle * angle_w

    reg = w_center * center + w_axes * axes + w_angle * angle
    denom = valid.clamp_min(1.0)
    reg_mean    = (reg * mask).sum() / denom
    center_loss = (w_center * center * mask).sum() / denom
    axes_loss   = (w_axes   * axes   * mask).sum() / denom
    angle_loss  = (w_angle  * angle  * mask).sum() / denom
    return reg_mean, center_loss, axes_loss, angle_loss

def total_loss(logits, reg_pred, y_cls, reg_tgt, lambda_reg=1.0, **kw):
    ce = F.cross_entropy(logits, y_cls)
    mask = (y_cls == 1).float()
    reg, center_loss, axes_loss, angle_loss = regression_loss_v2(reg_pred, reg_tgt, mask, **kw)
    return ce + lambda_reg * reg, ce, reg, center_loss, axes_loss, angle_loss
