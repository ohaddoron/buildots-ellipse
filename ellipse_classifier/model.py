import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from ellipse_classifier.losses import total_loss
from ellipse_classifier.config import ModelConstants

class EllipseNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        in_feats = ModelConstants.VGG16_OUTPUT_SIZE
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_feats, ModelConstants.SHARED_LAYER_SIZE),
            nn.ReLU(inplace=True),
            nn.Dropout(ModelConstants.DROPOUT_RATE),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(ModelConstants.SHARED_LAYER_SIZE, ModelConstants.CLASSIFICATION_LAYER_SIZE), 
            nn.ReLU(inplace=True), 
            nn.Dropout(ModelConstants.DROPOUT_RATE_HEAD),
            nn.Linear(ModelConstants.CLASSIFICATION_LAYER_SIZE, 2)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(ModelConstants.SHARED_LAYER_SIZE, ModelConstants.REGRESSION_LAYER_SIZE), 
            nn.ReLU(inplace=True), 
            nn.Dropout(ModelConstants.DROPOUT_RATE_HEAD),
            nn.Linear(ModelConstants.REGRESSION_LAYER_SIZE, ModelConstants.ELLIPSE_PARAMS)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        z = self.shared(x)
        logits = self.cls_head(z)
        reg = self.reg_head(z)
        
        # New coherent axis prediction approach:
        # reg[:, 2] = log(max_axis) - the larger axis in log-space
        # reg[:, 3] = log(axis_diff) - the difference between axes in log-space
        # Then: a = max_axis, b = max_axis - axis_diff (ensuring a >= b)
        
        # Extract raw predictions
        px, py, pl_max_axis, pl_axis_diff, psin, pcos = reg.unbind(-1)
        
        # Convert to actual values using softplus for positivity
        max_axis = torch.nn.functional.softplus(pl_max_axis)
        axis_diff = torch.nn.functional.softplus(pl_axis_diff)
        
        # Derive a and b coherently: a = max_axis, b = max_axis - axis_diff
        # This ensures a >= b by construction
        a = max_axis
        b = torch.clamp(max_axis - axis_diff, min=1e-6)  # Ensure b > 0
        
        # Convert back to log-space for loss computation
        la = torch.log(a)
        lb = torch.log(b)
        
        # Normalize sin and cos outputs to ensure unit norm
        sin_cos = torch.stack([psin, pcos], dim=-1)
        norm = torch.norm(sin_cos, dim=-1, keepdim=True).clamp_min(1e-8)
        normalized_sin_cos = sin_cos / norm
        
        # Create final tensor: [x, y, log(a), log(b), sin(2θ), cos(2θ)]
        reg_final = torch.stack([px, py, la, lb, normalized_sin_cos[:, 0], normalized_sin_cos[:, 1]], dim=-1)
        
        return logits, reg_final

    def compute_training_loss(self, batch, angle_warmup_factor, hparams):
        """Compute training loss for the batch."""
        xb, yb_cls, yb_reg, _ = batch
        logits, reg = self.forward(xb)
        
        # Compute total loss using the existing total_loss function
        loss, ce, reg_loss, center_loss, axes_loss, angle_loss = total_loss(
            logits, reg, yb_cls, yb_reg,
            lambda_reg=hparams.lambda_reg,
            w_center=hparams.w_center,
            w_axes=hparams.w_axes,
            w_angle=hparams.w_angle,
            circularity_weight=hparams.circularity_weight,
            min_circularity_weight=hparams.min_circularity_weight,
            training_phase=hparams.training_phase,
            angle_warmup_factor=angle_warmup_factor,
            circularity_threshold=hparams.circularity_threshold,
            use_huber=hparams.use_huber,
            huber_delta=hparams.huber_delta,
            eps=hparams.eps,
            centers_mode="01",  # Match normalize_params center_mode="01"
            angles_mode="double",  # Match normalize_params sin(2θ), cos(2θ)
        )
        
        return {
            'total_loss': loss,
            'ce': ce,
            'reg_loss': reg_loss,
            'center_loss': center_loss,
            'axes_loss': axes_loss,
            'angle_loss': angle_loss,
            'logits': logits,
            'reg_pred': reg,
            'reg_target': yb_reg
        }

    def compute_validation_predictions(self, batch, hparams):
        """Compute validation predictions for the batch."""
        xb, yb_cls, yb_reg, _ = batch
        logits, reg = self.forward(xb)
        
        return {
            'logits': logits,
            'reg_pred': reg,
            'reg_target': yb_reg
        }
