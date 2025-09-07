import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MultiEllipseNet(nn.Module):
    """
    Multi-ellipse detection network that can handle up to 3 ellipses per image.
    
    Architecture:
    - Shared backbone (VGG16)
    - Classification head: determines if image contains an ellipse (line vs ellipse)
    - Multi-ellipse regression head: outputs parameters for up to 3 ellipses
    - Ranking head: ranks the 3 ellipses by probability of being the "correct" one
    
    The network internally selects the best ellipse based on ranking and outputs
    only that ellipse, maintaining the same interface as the original EllipseNet.
    """
    
    def __init__(self, pretrained: bool = True, max_ellipses: int = 3):
        super().__init__()
        self.max_ellipses = max_ellipses
        
        # Shared backbone
        vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        in_feats = 512 * 7 * 7
        
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_feats, 1028),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        
        # Classification head (line vs ellipse)
        self.cls_head = nn.Sequential(
            nn.Linear(1028, 256), 
            nn.ReLU(inplace=True), 
            nn.Dropout(0.2),
            nn.Linear(256, 2)
        )
        
        # Multi-ellipse regression head (outputs parameters for max_ellipses ellipses)
        # Each ellipse has 6 parameters: [x, y, log(max_axis), log(axis_diff), sin(2θ), cos(2θ)]
        self.multi_reg_head = nn.Sequential(
            nn.Linear(1028, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, max_ellipses * 6)  # 6 parameters per ellipse
        )
        
        # Ranking head (ranks ellipses by probability of being correct)
        self.ranking_head = nn.Sequential(
            nn.Linear(1028, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, max_ellipses)  # Outputs ranking scores for each ellipse
        )
        
    def forward(self, x):
        """
        Forward pass that maintains the same interface as EllipseNet.
        
        Returns:
            logits: Classification logits [batch_size, 2] (line vs ellipse)
            reg: Regression parameters for the best ellipse [batch_size, 6]
        """
        # Extract shared features
        x = self.features(x)
        x = self.avgpool(x)
        z = self.shared(x)
        
        # Classification (line vs ellipse)
        logits = self.cls_head(z)
        
        # Multi-ellipse regression
        multi_reg_raw = self.multi_reg_head(z)
        batch_size = multi_reg_raw.shape[0]
        
        # Reshape to [batch_size, max_ellipses, 6]
        multi_reg = multi_reg_raw.view(batch_size, self.max_ellipses, 6)
        
        # Process each ellipse's parameters
        multi_reg_processed = []
        for i in range(self.max_ellipses):
            ellipse_reg = multi_reg[:, i, :]  # [batch_size, 6]
            
            # Extract raw predictions
            px, py, pl_max_axis, pl_axis_diff, psin, pcos = ellipse_reg.unbind(-1)
            
            # Convert to actual values using softplus for positivity
            max_axis = torch.nn.functional.softplus(pl_max_axis)
            axis_diff = torch.nn.functional.softplus(pl_axis_diff)
            
            # Derive a and b coherently: a = max_axis, b = max_axis - axis_diff
            a = max_axis
            b = torch.clamp(max_axis - axis_diff, min=1e-6)
            
            # Convert back to log-space for loss computation
            la = torch.log(a)
            lb = torch.log(b)
            
            # Normalize sin and cos outputs to ensure unit norm
            sin_cos = torch.stack([psin, pcos], dim=-1)
            norm = torch.norm(sin_cos, dim=-1, keepdim=True).clamp_min(1e-8)
            normalized_sin_cos = sin_cos / norm
            
            # Create processed ellipse parameters
            processed_ellipse = torch.stack([px, py, la, lb, normalized_sin_cos[:, 0], normalized_sin_cos[:, 1]], dim=-1)
            multi_reg_processed.append(processed_ellipse)
        
        # Stack processed ellipses: [batch_size, max_ellipses, 6]
        multi_reg_processed = torch.stack(multi_reg_processed, dim=1)
        
        # Ranking scores for each ellipse
        ranking_scores = self.ranking_head(z)  # [batch_size, max_ellipses]
        
        # Select the best ellipse based on ranking scores
        best_ellipse_idx = torch.argmax(ranking_scores, dim=1)  # [batch_size]
        
        # Extract the best ellipse for each sample in the batch
        reg = multi_reg_processed[torch.arange(batch_size), best_ellipse_idx]  # [batch_size, 6]
        
        return logits, reg
    
    def forward_with_ranking(self, x):
        """
        Forward pass that returns all ellipses and ranking information.
        Used internally for training and detailed analysis.
        
        Returns:
            logits: Classification logits [batch_size, 2]
            multi_reg: All ellipse parameters [batch_size, max_ellipses, 6]
            ranking_scores: Ranking scores [batch_size, max_ellipses]
            best_ellipse_idx: Index of best ellipse [batch_size]
        """
        # Extract shared features
        x = self.features(x)
        x = self.avgpool(x)
        z = self.shared(x)
        
        # Classification
        logits = self.cls_head(z)
        
        # Multi-ellipse regression
        multi_reg_raw = self.multi_reg_head(z)
        batch_size = multi_reg_raw.shape[0]
        multi_reg = multi_reg_raw.view(batch_size, self.max_ellipses, 6)
        
        # Process each ellipse's parameters
        multi_reg_processed = []
        for i in range(self.max_ellipses):
            ellipse_reg = multi_reg[:, i, :]
            
            # Extract raw predictions
            px, py, pl_max_axis, pl_axis_diff, psin, pcos = ellipse_reg.unbind(-1)
            
            # Convert to actual values
            max_axis = torch.nn.functional.softplus(pl_max_axis)
            axis_diff = torch.nn.functional.softplus(pl_axis_diff)
            
            # Derive a and b coherently
            a = max_axis
            b = torch.clamp(max_axis - axis_diff, min=1e-6)
            
            # Convert back to log-space
            la = torch.log(a)
            lb = torch.log(b)
            
            # Normalize sin and cos
            sin_cos = torch.stack([psin, pcos], dim=-1)
            norm = torch.norm(sin_cos, dim=-1, keepdim=True).clamp_min(1e-8)
            normalized_sin_cos = sin_cos / norm
            
            # Create processed ellipse parameters
            processed_ellipse = torch.stack([px, py, la, lb, normalized_sin_cos[:, 0], normalized_sin_cos[:, 1]], dim=-1)
            multi_reg_processed.append(processed_ellipse)
        
        # Stack processed ellipses
        multi_reg_processed = torch.stack(multi_reg_processed, dim=1)
        
        # Ranking scores
        ranking_scores = self.ranking_head(z)
        
        # Best ellipse index
        best_ellipse_idx = torch.argmax(ranking_scores, dim=1)
        
        return logits, multi_reg_processed, ranking_scores, best_ellipse_idx


def soft_dice_loss(pred_mask, target_mask, smooth=1e-6):
    """
    Compute soft Dice loss between predicted and target masks.
    
    Args:
        pred_mask: Predicted mask [batch_size, height, width]
        target_mask: Target mask [batch_size, height, width]
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        Dice loss (1 - dice_coefficient)
    """
    intersection = (pred_mask * target_mask).sum(dim=(1, 2))
    union = pred_mask.sum(dim=(1, 2)) + target_mask.sum(dim=(1, 2))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def create_ellipse_mask(ellipse_params, img_size=224, device=None):
    """
    Create binary masks for ellipses from regression parameters.
    
    Args:
        ellipse_params: Ellipse parameters [batch_size, 6] or [batch_size, max_ellipses, 6]
                       Format: [x, y, log(a), log(b), sin(2θ), cos(2θ)]
        img_size: Size of the output mask
        device: Device to create masks on
    
    Returns:
        Binary masks [batch_size, img_size, img_size] or [batch_size, max_ellipses, img_size, img_size]
    """
    if ellipse_params.dim() == 2:
        # Single ellipse per sample
        batch_size = ellipse_params.shape[0]
        masks = torch.zeros(batch_size, img_size, img_size, device=device)
        
        for i in range(batch_size):
            x, y, la, lb, sin_2theta, cos_2theta = ellipse_params[i]
            
            # Convert from normalized coordinates to pixel coordinates
            cx = (x + 1) * 0.5 * img_size
            cy = (y + 1) * 0.5 * img_size
            
            # Convert from log-space to pixel space
            a = torch.exp(la) * img_size * 0.5
            b = torch.exp(lb) * img_size * 0.5
            
            # Convert from sin/cos representation to angle
            theta = 0.5 * torch.atan2(sin_2theta, cos_2theta)
            
            # Create coordinate grids
            y_coords, x_coords = torch.meshgrid(
                torch.arange(img_size, device=device, dtype=torch.float32),
                torch.arange(img_size, device=device, dtype=torch.float32),
                indexing='ij'
            )
            
            # Translate coordinates to ellipse center
            x_centered = x_coords - cx
            y_centered = y_coords - cy
            
            # Rotate coordinates
            cos_theta = torch.cos(theta)
            sin_theta = torch.sin(theta)
            x_rot = x_centered * cos_theta + y_centered * sin_theta
            y_rot = -x_centered * sin_theta + y_centered * cos_theta
            
            # Check if points are inside ellipse
            ellipse_condition = (x_rot**2 / (a**2) + y_rot**2 / (b**2)) <= 1.0
            masks[i] = ellipse_condition.float()
        
        return masks
    
    elif ellipse_params.dim() == 3:
        # Multiple ellipses per sample
        batch_size, max_ellipses, _ = ellipse_params.shape
        masks = torch.zeros(batch_size, max_ellipses, img_size, img_size, device=device)
        
        for i in range(batch_size):
            for j in range(max_ellipses):
                x, y, la, lb, sin_2theta, cos_2theta = ellipse_params[i, j]
                
                # Convert coordinates
                cx = (x + 1) * 0.5 * img_size
                cy = (y + 1) * 0.5 * img_size
                a = torch.exp(la) * img_size * 0.5
                b = torch.exp(lb) * img_size * 0.5
                theta = 0.5 * torch.atan2(sin_2theta, cos_2theta)
                
                # Create coordinate grids
                y_coords, x_coords = torch.meshgrid(
                    torch.arange(img_size, device=device, dtype=torch.float32),
                    torch.arange(img_size, device=device, dtype=torch.float32),
                    indexing='ij'
                )
                
                # Transform coordinates
                x_centered = x_coords - cx
                y_centered = y_coords - cy
                cos_theta = torch.cos(theta)
                sin_theta = torch.sin(theta)
                x_rot = x_centered * cos_theta + y_centered * sin_theta
                y_rot = -x_centered * sin_theta + y_centered * cos_theta
                
                # Check ellipse condition
                ellipse_condition = (x_rot**2 / (a**2) + y_rot**2 / (b**2)) <= 1.0
                masks[i, j] = ellipse_condition.float()
        
        return masks
    
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {ellipse_params.dim()}D")