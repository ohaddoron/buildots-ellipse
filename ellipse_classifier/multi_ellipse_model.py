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
    
    def __init__(self, pretrained: bool = True, max_ellipses: int = 3, ranking_strategy: str = "learned"):
        super().__init__()
        self.max_ellipses = max_ellipses
        self.ranking_strategy = ranking_strategy
        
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
        
        # Ranking head (only for learned ranking strategy)
        if self.ranking_strategy == "learned":
            self.ranking_head = nn.Sequential(
                nn.Linear(1028, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(256, max_ellipses)  # Outputs ranking scores for each ellipse
            )
        else:
            self.ranking_head = None
        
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
        
        # Ranking scores for each ellipse (strategy-dependent)
        if self.ranking_strategy == "learned":
            ranking_scores = self.ranking_head(z)  # [batch_size, max_ellipses]
            best_ellipse_idx = torch.argmax(ranking_scores, dim=1)  # [batch_size]
        else:
            # For non-learned strategies, create dummy ranking scores
            ranking_scores = torch.zeros(batch_size, self.max_ellipses, device=x.device)
            best_ellipse_idx = self._select_best_ellipse_heuristic(multi_reg_processed)
        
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
        
        # Ranking scores (strategy-dependent)
        if self.ranking_strategy == "learned":
            ranking_scores = self.ranking_head(z)
            best_ellipse_idx = torch.argmax(ranking_scores, dim=1)
        else:
            # For non-learned strategies, create dummy ranking scores
            ranking_scores = torch.zeros(batch_size, self.max_ellipses, device=x.device)
            best_ellipse_idx = self._select_best_ellipse_heuristic(multi_reg_processed)
        
        return logits, multi_reg_processed, ranking_scores, best_ellipse_idx

    def find_best_ellipse_match(self, multi_reg, yb_reg, img_wh):
        """
        Find the best matching ellipse from multi_reg based on soft Dice loss.
        
        Args:
            multi_reg: Multi-ellipse predictions [batch_size, max_ellipses, 6]
            yb_reg: Ground truth ellipse parameters [batch_size, 6]
            img_wh: Image dimensions [batch_size, 2]
            
        Returns:
            best_match_idx: Index of best matching ellipse [batch_size]
            best_match_reg: Best matching ellipse parameters [batch_size, 6]
        """
        batch_size = multi_reg.shape[0]
        best_match_idx = torch.zeros(batch_size, dtype=torch.long, device=multi_reg.device)
        best_match_reg = torch.zeros_like(yb_reg)
        
        for i in range(batch_size):
            # Create masks for all predicted ellipses and ground truth
            pred_masks = create_ellipse_mask(multi_reg[i], device=multi_reg.device)  # [max_ellipses, H, W]
            gt_mask = create_ellipse_mask(yb_reg[i:i+1], device=multi_reg.device)[0]  # [H, W]
            
            # Compute Dice loss for each predicted ellipse
            dice_losses = []
            for j in range(self.max_ellipses):
                dice_loss = soft_dice_loss(pred_masks[j:j+1], gt_mask.unsqueeze(0))
                dice_losses.append(dice_loss)
            
            # Find best match (lowest Dice loss)
            dice_losses = torch.stack(dice_losses)
            best_idx = torch.argmin(dice_losses)
            best_match_idx[i] = best_idx
            best_match_reg[i] = multi_reg[i, best_idx]
        
        return best_match_idx, best_match_reg

    def _select_best_ellipse_heuristic(self, multi_reg):
        """
        Select the best ellipse using heuristic strategies.
        
        Args:
            multi_reg: Multi-ellipse predictions [batch_size, max_ellipses, 6]
            
        Returns:
            best_ellipse_idx: Index of best ellipse for each sample [batch_size]
        """
        batch_size = multi_reg.shape[0]
        best_ellipse_idx = torch.zeros(batch_size, dtype=torch.long, device=multi_reg.device)
        
        if self.ranking_strategy == "largest":
            # Select the ellipse with the largest area (a * b)
            # multi_reg format: [x, y, log(a), log(b), sin(2θ), cos(2θ)]
            log_a = multi_reg[:, :, 2]  # [batch_size, max_ellipses]
            log_b = multi_reg[:, :, 3]  # [batch_size, max_ellipses]
            areas = torch.exp(log_a) * torch.exp(log_b)  # [batch_size, max_ellipses]
            best_ellipse_idx = torch.argmax(areas, dim=1)
            
        elif self.ranking_strategy == "smallest":
            # Select the ellipse with the smallest area
            log_a = multi_reg[:, :, 2]
            log_b = multi_reg[:, :, 3]
            areas = torch.exp(log_a) * torch.exp(log_b)
            best_ellipse_idx = torch.argmin(areas, dim=1)
            
        elif self.ranking_strategy == "most_circular":
            # Select the ellipse closest to a circle (b/a closest to 1)
            log_a = multi_reg[:, :, 2]
            log_b = multi_reg[:, :, 3]
            a = torch.exp(log_a)
            b = torch.exp(log_b)
            circularity = torch.min(a, b) / torch.max(a, b)  # [batch_size, max_ellipses]
            best_ellipse_idx = torch.argmax(circularity, dim=1)
            
        elif self.ranking_strategy == "least_circular":
            # Select the most elongated ellipse (b/a furthest from 1)
            log_a = multi_reg[:, :, 2]
            log_b = multi_reg[:, :, 3]
            a = torch.exp(log_a)
            b = torch.exp(log_b)
            circularity = torch.min(a, b) / torch.max(a, b)
            best_ellipse_idx = torch.argmin(circularity, dim=1)
            
        elif self.ranking_strategy == "first":
            # Always select the first ellipse (index 0)
            best_ellipse_idx = torch.zeros(batch_size, dtype=torch.long, device=multi_reg.device)
            
        elif self.ranking_strategy == "random":
            # Randomly select an ellipse (for baseline comparison)
            best_ellipse_idx = torch.randint(0, self.max_ellipses, (batch_size,), device=multi_reg.device)
            
        else:
            # Default to largest if unknown strategy
            log_a = multi_reg[:, :, 2]
            log_b = multi_reg[:, :, 3]
            areas = torch.exp(log_a) * torch.exp(log_b)
            best_ellipse_idx = torch.argmax(areas, dim=1)
            
        return best_ellipse_idx

    def compute_training_loss(self, batch, angle_warmup_factor, hparams):
        """Compute training loss for the batch."""
        xb, yb_cls, yb_reg, img_wh = batch
        logits, multi_reg, ranking_scores, best_ellipse_idx = self.forward_with_ranking(xb)
        
        # Find best matching ellipse based on soft Dice loss
        best_match_idx, best_match_reg = self.find_best_ellipse_match(multi_reg, yb_reg, img_wh)
        
        # Total loss (classification + regression on best matching ellipse)
        from ellipse_classifier.losses import total_loss
        loss, ce, reg_loss, center_loss, axes_loss, angle_loss = total_loss(
            logits, best_match_reg, yb_cls, yb_reg,
            lambda_reg=hparams.lambda_reg,
            w_center=hparams.w_center, w_axes=hparams.w_axes, w_angle=hparams.w_angle,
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
        
        # Ranking loss: only for learned ranking strategy
        if self.ranking_strategy == "learned":
            ranking_loss = F.cross_entropy(ranking_scores, best_match_idx)
            total_loss_value = loss + hparams.lambda_ranking * ranking_loss
        else:
            ranking_loss = torch.tensor(0.0, device=loss.device)
            total_loss_value = loss  # No ranking loss for heuristic strategies
        
        return {
            'total_loss': total_loss_value,
            'ce': ce,
            'reg_loss': reg_loss,
            'center_loss': center_loss,
            'axes_loss': axes_loss,
            'angle_loss': angle_loss,
            'ranking_loss': ranking_loss,
            'logits': logits,
            'reg_pred': best_match_reg,
            'reg_target': yb_reg
        }

    def compute_validation_predictions(self, batch, hparams):
        """Compute validation predictions for the batch."""
        xb, yb_cls, yb_reg, img_wh = batch
        logits, multi_reg, ranking_scores, best_ellipse_idx = self.forward_with_ranking(xb)
        
        # Find best matching ellipse based on soft Dice loss
        best_match_idx, best_match_reg = self.find_best_ellipse_match(multi_reg, yb_reg, img_wh)
        
        return {
            'logits': logits,
            'reg_pred': best_match_reg,
            'reg_target': yb_reg
        }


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