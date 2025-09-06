import torch
import torch.nn as nn
from torchvision import models

class EllipseNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        in_feats = 512 * 7 * 7
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_feats, 1028),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(1028, 256), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(256, 2)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(1028, 256), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(256, 6)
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
