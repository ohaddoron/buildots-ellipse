#!/usr/bin/env python3
"""
PyTorch Lightning-based evaluator for ellipse detection models.
Uses Lightning conventions for model loading, inference, and evaluation.
"""

import os
import json
import numpy as np
import torch
import pytorch_lightning as pl
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    precision_recall_curve, auc
)

from .model_lightning import EllipseLitModule
from .multi_ellipse_lightning import MultiEllipseLitModule
from .data import EllipseDataset
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')


class LightningEllipseEvaluator:
    """PyTorch Lightning-based evaluator for ellipse detection models."""

    def __init__(self, 
                 manifest_path: str,
                 img_root: str = None,
                 batch_size: int = 32,
                 img_size: int = 224,
                 num_workers: int = 4,
                 device: str = None,
                 compute_shape_metrics: bool = True,
                 # Filter configuration parameters
                 use_gradient_cleaning: bool = False,
                 gradient_cleaning_method: str = "sobel",
                 exclude_circles: bool = False,
                 circle_threshold: float = 0.9,
                 # Auto-detection parameters
                 auto_detect_filters: bool = True):
        """
        Initialize the Lightning-based evaluator.
        
        Args:
            manifest_path: Path to the manifest CSV file
            img_root: Root directory for images
            batch_size: Batch size for evaluation
            img_size: Input image size
            num_workers: Number of data loading workers
            device: Device to use ('cuda', 'cpu', or None for auto)
            compute_shape_metrics: Whether to compute expensive shape overlap metrics
            use_gradient_cleaning: Whether to apply gradient-based background cleaning
            gradient_cleaning_method: Method for gradient cleaning ("sobel", "laplacian", "canny", "bilateral", "gaussian", "adaptive", "otsu")
            exclude_circles: Whether to filter out near-circular ellipses
            circle_threshold: Threshold for circularity (min(a,b)/max(a,b) >= threshold = circle)
            auto_detect_filters: Whether to automatically detect filter configuration from loaded models
        """
        self.manifest_path = manifest_path
        self.img_root = img_root
        self.batch_size = batch_size
        self.img_size = img_size
        self.num_workers = num_workers
        self.compute_shape_metrics = compute_shape_metrics
        
        # Store filter configuration
        self.use_gradient_cleaning = use_gradient_cleaning
        self.gradient_cleaning_method = gradient_cleaning_method
        self.exclude_circles = exclude_circles
        self.circle_threshold = circle_threshold
        self.auto_detect_filters = auto_detect_filters
        
        # Initialize dataset with filter configuration
        self.dataset = EllipseDataset(
            manifest_path, 
            img_root=img_root, 
            train=False,
            img_size=img_size,
            exclude_circles=exclude_circles,
            circle_threshold=circle_threshold,
            use_gradient_cleaning=use_gradient_cleaning,
            gradient_cleaning_method=gradient_cleaning_method
        )
        self.loader = DataLoader(
            self.dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=num_workers
        )
        
        # Store loaded models
        self.models = {}
        
        # Set up device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        # Note: Comprehensive metrics are now handled by the model itself
            
        # Set up trainer for evaluation
        self.trainer = pl.Trainer(
            accelerator='gpu' if self.device == 'cuda' else 'cpu',
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=True,
            enable_model_summary=False
        )
        
    def load_model(self, checkpoint_path: str, model_name: str = None, model_type: str = "auto") -> Union[EllipseLitModule, MultiEllipseLitModule]:
        """
        Load a trained Lightning model from checkpoint.
        
        Args:
            checkpoint_path: Path to the Lightning checkpoint
            model_name: Name for the model (defaults to checkpoint filename)
            model_type: Model type ("single", "multi", or "auto" to detect from checkpoint)
            
        Returns:
            Loaded Lightning model
        """
        if model_name is None:
            model_name = Path(checkpoint_path).stem
            
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Auto-detect model type from checkpoint if needed
        if model_type == "auto":
            try:
                # Try to load as single ellipse model first
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                hyperparameters = checkpoint.get('hyper_parameters', {})
                
                # Check if it's a multi-ellipse model by looking for max_ellipses parameter
                if 'max_ellipses' in hyperparameters:
                    model_type = "multi"
                else:
                    model_type = "single"
            except Exception:
                # Default to single if detection fails
                model_type = "single"
        
        # Load model using Lightning's load_from_checkpoint
        # Try unified interface first, then fall back to separate modules
        try:
            from ellipse_classifier.unified_lightning import UnifiedEllipseLitModule
            from ellipse_classifier.model import EllipseNet
            from ellipse_classifier.multi_ellipse_model import MultiEllipseNet
            
            if model_type == "single":
                # Try unified interface first
                try:
                    # Create the network first, then load the unified module
                    network = EllipseNet()
                    model = UnifiedEllipseLitModule.load_from_checkpoint(
                        checkpoint_path,
                        network=network,
                        map_location=self.device
                    )
                    print(f"✅ Loaded {model_name} with UnifiedEllipseLitModule")
                except Exception as e:
                    print(f"⚠️ Failed to load {model_name} with UnifiedEllipseLitModule: {e}")
                    print(f"🔄 Falling back to EllipseLitModule...")
                    # Fall back to old separate module
                    model = EllipseLitModule.load_from_checkpoint(
                        checkpoint_path,
                        map_location=self.device
                    )
            elif model_type == "multi":
                # Try unified interface first
                try:
                    # Create the network first, then load the unified module
                    # Try to get ranking strategy from checkpoint hyperparameters
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    hyperparameters = checkpoint.get('hyper_parameters', {})
                    ranking_strategy = hyperparameters.get('ranking_strategy', 'learned')
                    max_ellipses = hyperparameters.get('max_ellipses', 3)
                    
                    # Create network with the same architecture as training
                    network = MultiEllipseNet(
                        ranking_strategy=ranking_strategy,
                        max_ellipses=max_ellipses
                    )
                    
                    # Use non-strict loading for ranking head compatibility
                    model = self._load_model_non_strict_ranking(
                        UnifiedEllipseLitModule,
                        checkpoint_path,
                        network=network
                    )
                    print(f"✅ Loaded {model_name} with UnifiedEllipseLitModule")
                except Exception as e:
                    print(f"⚠️ Failed to load {model_name} with UnifiedEllipseLitModule: {e}")
                    print(f"🔄 Falling back to MultiEllipseLitModule...")
                    # Fall back to old separate module with ranking strategy using non-strict loading
                    model = self._load_model_non_strict_ranking(
                        MultiEllipseLitModule,
                        checkpoint_path,
                        ranking_strategy=ranking_strategy,
                        max_ellipses=max_ellipses
                    )
            else:
                raise ValueError(f"Unknown model type: {model_type}")
                
        except ImportError:
            # Fall back to old separate modules if unified interface not available
            if model_type == "single":
                model = EllipseLitModule.load_from_checkpoint(
                    checkpoint_path,
                    map_location=self.device
                )
            elif model_type == "multi":
                # Get hyperparameters for multi-ellipse model
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                hyperparameters = checkpoint.get('hyper_parameters', {})
                ranking_strategy = hyperparameters.get('ranking_strategy', 'learned')
                max_ellipses = hyperparameters.get('max_ellipses', 3)
                
                # Use non-strict loading for ranking head compatibility
                model = self._load_model_non_strict_ranking(
                    MultiEllipseLitModule,
                    checkpoint_path,
                    ranking_strategy=ranking_strategy,
                    max_ellipses=max_ellipses
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")
        
        # Set to evaluation mode and move to correct device
        model.eval()
        model = model.to(self.device)
        
        # Log device information for debugging
        print(f"📱 Model {model_name} loaded on device: {next(model.parameters()).device}")
        
        self.models[model_name] = {
            'model': model,
            'checkpoint_path': checkpoint_path
        }
        
        # Auto-detect and apply filter configuration if enabled
        if self.auto_detect_filters:
            self._auto_detect_and_apply_filters(checkpoint_path, model_name)
        
        return model
    
    def _load_model_non_strict_ranking(self, model_class, checkpoint_path, **kwargs):
        """
        Load a model with non-strict ranking head loading.
        
        This method handles cases where the checkpoint has ranking head weights
        but the current model doesn't need them (or vice versa).
        
        Args:
            model_class: The Lightning module class to load
            checkpoint_path: Path to the checkpoint
            **kwargs: Additional arguments to pass to load_from_checkpoint
            
        Returns:
            Loaded model
        """
        try:
            # First try normal loading
            return model_class.load_from_checkpoint(
                checkpoint_path,
                map_location=self.device,
                **kwargs
            )
        except Exception as e:
            if "ranking_head" in str(e) and ("Missing key" in str(e) or "Unexpected key" in str(e)):
                print(f"🔄 Ranking head mismatch detected, attempting non-strict loading...")
                
                # Load checkpoint manually
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                # Create model instance
                model = model_class(**kwargs)
                
                # Get state dict from checkpoint
                state_dict = checkpoint['state_dict']
                
                # Filter out ranking head keys if they cause issues
                model_state_dict = model.state_dict()
                filtered_state_dict = {}
                
                for key, value in state_dict.items():
                    # Skip ranking head keys if they don't exist in current model
                    if 'ranking_head' in key and key not in model_state_dict:
                        print(f"   ⏭️  Skipping ranking head key: {key}")
                        continue
                    # Skip keys that don't exist in current model
                    elif key not in model_state_dict:
                        print(f"   ⏭️  Skipping missing key: {key}")
                        continue
                    else:
                        filtered_state_dict[key] = value
                
                # Load the filtered state dict
                model.load_state_dict(filtered_state_dict, strict=False)
                
                # Load other checkpoint data
                if 'hyper_parameters' in checkpoint:
                    model.hparams.update(checkpoint['hyper_parameters'])
                
                # Move model to correct device
                model = model.to(self.device)
                
                print(f"   ✅ Non-strict loading successful")
                print(f"   📱 Model moved to device: {next(model.parameters()).device}")
                return model
            else:
                # Re-raise if it's not a ranking head issue
                raise e
    
    def _parse_filter_from_description(self, model_name: str):
        """
        Parse filter configuration from model description.
        
        Expected format: "Model Name:filter_type" or "Model Name:None"
        Supported filter types: sobel, canny, adaptive, laplacian, bilateral, gaussian, otsu, None
        
        Args:
            model_name: Model name/description
            
        Returns:
            tuple: (use_gradient_cleaning, gradient_cleaning_method)
        """
        # Split by colon to get filter information
        parts = model_name.split(':')
        
        if len(parts) < 2:
            # No filter information in description
            return False, "sobel"
        
        filter_part = parts[-1].strip().lower()
        
        # Check for None or no filter
        if filter_part in ['none', 'no_filter', 'baseline', '']:
            return False, "sobel"
        
        # Check for supported filter types
        supported_filters = ['sobel', 'canny', 'adaptive', 'laplacian', 'bilateral', 'gaussian', 'otsu']
        
        if filter_part in supported_filters:
            return True, filter_part
        
        # If filter type not recognized, default to no filtering
        print(f"⚠️ Unrecognized filter type '{filter_part}' in model name '{model_name}'")
        print(f"   Supported filters: {supported_filters + ['none']}")
        return False, "sobel"
    
    def _auto_detect_and_apply_filters(self, checkpoint_path: str, model_name: str):
        """
        Auto-detect filter configuration from model description and recreate dataset if needed.
        
        Args:
            checkpoint_path: Path to the model checkpoint
            model_name: Name of the model (may contain filter information)
        """
        try:
            # Parse filter configuration from model description
            detected_use_gradient_cleaning, detected_gradient_cleaning_method = self._parse_filter_from_description(model_name)
            
            # For now, we'll use default values for other parameters
            # These could be extended to also parse from description if needed
            detected_exclude_circles = False
            detected_circle_threshold = 0.9
            
            # Check if current dataset configuration matches detected configuration
            config_matches = (
                self.use_gradient_cleaning == detected_use_gradient_cleaning and
                self.gradient_cleaning_method == detected_gradient_cleaning_method and
                self.exclude_circles == detected_exclude_circles and
                abs(self.circle_threshold - detected_circle_threshold) < 1e-6
            )
            
            if not config_matches:
                print(f"🔄 Auto-detecting filter configuration for {model_name}...")
                print(f"   Parsed from description: gradient_cleaning={detected_use_gradient_cleaning}, method={detected_gradient_cleaning_method}")
                
                # Update filter configuration
                self.use_gradient_cleaning = detected_use_gradient_cleaning
                self.gradient_cleaning_method = detected_gradient_cleaning_method
                self.exclude_circles = detected_exclude_circles
                self.circle_threshold = detected_circle_threshold
                
                # Recreate dataset with correct filter configuration
                print(f"🔄 Recreating dataset with detected filter configuration...")
                self.dataset = EllipseDataset(
                    self.manifest_path, 
                    img_root=self.img_root, 
                    train=False,
                    img_size=self.img_size,
                    exclude_circles=self.exclude_circles,
                    circle_threshold=self.circle_threshold,
                    use_gradient_cleaning=self.use_gradient_cleaning,
                    gradient_cleaning_method=self.gradient_cleaning_method
                )
                self.loader = DataLoader(
                    self.dataset, 
                    batch_size=self.batch_size, 
                    shuffle=False,
                    num_workers=self.num_workers
                )
                print(f"✅ Dataset recreated with filter configuration for {model_name}")
            else:
                print(f"✅ Filter configuration already matches for {model_name}")
                
        except Exception as e:
            print(f"⚠️ Could not auto-detect filter configuration for {model_name}: {e}")
            print(f"   Using current configuration: gradient_cleaning={self.use_gradient_cleaning}, method={self.gradient_cleaning_method}")
    
    def evaluate_model(self, model_name: str, use_comprehensive_metrics: bool = True, collect_samples: bool = False) -> Dict:
        """
        Evaluate a single model using comprehensive metrics.
        
        Args:
            model_name: Name of the model to evaluate
            use_comprehensive_metrics: Whether to use comprehensive metrics or Lightning's built-in metrics
            collect_samples: Whether to collect best/worst samples for visualization
            
        Returns:
            Dictionary containing evaluation results
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not loaded. Call load_model() first.")
            
        model = self.models[model_name]['model']
        
        if use_comprehensive_metrics:
            return self._evaluate_with_comprehensive_metrics(model, model_name, collect_samples)
        else:
            return self._evaluate_with_lightning_metrics(model)
    
    def _evaluate_with_comprehensive_metrics(self, model: EllipseLitModule, model_name: str, collect_samples: bool = False) -> Dict:
        """Evaluate model using comprehensive metrics from the model itself."""
        # Set model to evaluation mode
        model.eval()
        
        print(f"🚀 Running comprehensive evaluation for {model_name}...")
        print(f"📱 Evaluator device: {self.device}")
        print(f"📱 Model device: {next(model.parameters()).device}")
        
        # Reset model's comprehensive metrics (if available)
        if hasattr(model, 'comprehensive_metrics'):
            model.comprehensive_metrics.reset()
        else:
            # For old models without comprehensive metrics, create a temporary one
            from ellipse_classifier.comprehensive_metrics import ComprehensiveEllipseMetrics
            model.comprehensive_metrics = ComprehensiveEllipseMetrics()
        
        # Initialize sample collection if requested
        if collect_samples:
            all_samples = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.loader):
                if batch_idx % 10 == 0:
                    print(f"  Processing batch {batch_idx}/{len(self.loader)}")
                
                # Move batch to device
                xb, yb_cls, yb_reg, img_wh = batch
                xb = xb.to(self.device)
                yb_cls = yb_cls.to(self.device)
                yb_reg = yb_reg.to(self.device)
                img_wh = img_wh.to(self.device)
                
                # Forward pass - handle both old and new model interfaces
                if hasattr(model, 'network'):
                    # New unified interface
                    logits, reg = model.network(xb)
                else:
                    # Old separate modules
                    logits, reg = model.net(xb)
                
                # Update model's comprehensive metrics
                model.comprehensive_metrics.update(
                    logits=logits,
                    reg_predictions=reg,
                    targets_cls=yb_cls,
                    targets_reg=yb_reg,
                    image_wh=img_wh,
                    compute_shape_metrics=self.compute_shape_metrics
                )
                
                # Collect samples for visualization if requested
                if collect_samples:
                    self._collect_samples_for_visualization(
                        xb, yb_cls, yb_reg, img_wh, logits, reg, all_samples
                    )
        
        # Get comprehensive metrics from the model
        if hasattr(model, 'get_comprehensive_metrics'):
            results = model.get_comprehensive_metrics()
        else:
            # For old models, compute metrics from the comprehensive_metrics object
            results = model.comprehensive_metrics.compute_metrics()
        
        # Add model info
        results['model_info'] = {
            'name': model_name,
            'checkpoint_path': self.models[model_name]['checkpoint_path'],
            'evaluation_type': 'comprehensive'
        }
        
        # Add samples if collected
        if collect_samples:
            results['samples'] = self._process_collected_samples(all_samples)
        
        return results
    
    def _evaluate_with_lightning_metrics(self, model: EllipseLitModule) -> Dict:
        """Evaluate model using Lightning's built-in validation metrics."""
        # Create a temporary trainer for this evaluation
        trainer = pl.Trainer(
            accelerator='gpu' if self.device == 'cuda' else 'cpu',
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=True,
            enable_model_summary=False,
            max_epochs=1
        )
        
        # Run validation using Lightning's built-in functionality
        validation_results = trainer.validate(model, self.loader)
        
        # Extract metrics from validation results
        val_metrics = validation_results[0]  # Lightning returns list of dicts
        
        # Convert Lightning metrics to our format
        results = self._convert_lightning_metrics(val_metrics, model)
        
        return results
    
    def evaluate_all_models(self, use_comprehensive_metrics: bool = True) -> Dict[str, Dict]:
        """
        Evaluate all loaded models.
        
        Args:
            use_comprehensive_metrics: Whether to use comprehensive metrics or Lightning's built-in metrics
        
        Returns:
            Dictionary mapping model names to their results
        """
        results = {}
        eval_type = "comprehensive" if use_comprehensive_metrics else "lightning"
        print(f"🚀 Running {eval_type} evaluation on {len(self.models)} models...")
        
        for model_name in self.models:
            print(f"📊 Evaluating {model_name}...")
            results[model_name] = self.evaluate_model(model_name, use_comprehensive_metrics=use_comprehensive_metrics)
        return results
    
    def _convert_lightning_metrics(self, val_metrics: Dict, model: EllipseLitModule) -> Dict:
        """Convert Lightning validation metrics to our standard format."""
        
        # Extract classification metrics
        classification = {
            'accuracy': val_metrics.get('val/acc', 0.0),
            'precision': 0.0,  # Will be computed separately
            'recall': 0.0,     # Will be computed separately
            'f1_score': val_metrics.get('val/f1', 0.0),
            'pr_auc': 0.0      # Will be computed separately
        }
        
        # Extract regression metrics
        regression = {
            'center_error': val_metrics.get('val/center_px', 0.0),
            'axis_a_error': val_metrics.get('val/a_rel', 0.0) * 100,  # Convert to percentage
            'axis_b_error': val_metrics.get('val/b_rel', 0.0) * 100,  # Convert to percentage
            'angle_error': val_metrics.get('val/angle_deg', 0.0)
        }
        
        # Get dataset info
        num_samples = len(self.dataset)
        num_ellipses = sum(1 for _, label, _, _ in self.dataset if label == 1)
        
        return {
            'classification': classification,
            'regression': regression,
            'num_samples': num_samples,
            'num_ellipses': num_ellipses,
            'lightning_metrics': val_metrics  # Keep original Lightning metrics
        }
    
    def get_predictions(self, model_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get detailed predictions for a model using Lightning's predict method.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Tuple of (predictions, targets, reg_predictions)
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not loaded.")
            
        model = self.models[model_name]['model']
        
        # Use Lightning's predict method
        predictions = self.trainer.predict(model, self.loader)
        
        # Process predictions (Lightning returns list of batch results)
        all_predictions = []
        all_targets = []
        all_reg_predictions = []
        
        for batch in self.loader:
            images, labels, targets, img_wh = batch
            
            with torch.no_grad():
                # Forward pass through the model
                logits, reg_params = model(images)
                pred_labels = logits.argmax(dim=1)
                
                all_predictions.extend(pred_labels.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                all_reg_predictions.extend(reg_params.cpu().numpy())
        
        return np.array(all_predictions), np.array(all_targets), np.array(all_reg_predictions)
    
    def save_results(self, results: Dict, output_path: str):
        """Save evaluation results to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def list_models(self) -> List[str]:
        """List all loaded model names."""
        return list(self.models.keys())
    
    def remove_model(self, model_name: str):
        """Remove a model from the evaluator."""
        if model_name in self.models:
            del self.models[model_name]
    
    def get_model_info(self, model_name: str) -> Dict:
        """Get information about a loaded model."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not loaded.")
            
        model = self.models[model_name]['model']
        
        return {
            'name': model_name,
            'checkpoint_path': self.models[model_name]['checkpoint_path'],
            'hyperparameters': model.hparams,
            'device': next(model.parameters()).device,
            'num_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)
        }
    
    def compare_models(self, model_names: List[str] = None) -> Dict:
        """
        Compare multiple models and return comparison metrics.
        
        Args:
            model_names: List of model names to compare (defaults to all loaded models)
            
        Returns:
            Dictionary with comparison results
        """
        if model_names is None:
            model_names = list(self.models.keys())
        
        if len(model_names) < 2:
            raise ValueError("Need at least 2 models for comparison")
        
        # Evaluate all models
        results = {}
        for name in model_names:
            results[name] = self.evaluate_model(name)
        
        # Create comparison summary
        comparison = {
            'models': model_names,
            'results': results,
            'best_accuracy': max(results[name]['classification']['accuracy'] for name in model_names),
            'best_f1': max(results[name]['classification']['f1_score'] for name in model_names),
            'lowest_center_error': min(results[name]['regression']['center_error'] for name in model_names),
            'lowest_angle_error': min(results[name]['regression']['angle_error'] for name in model_names)
        }
        
        # Find best model for each metric
        best_models = {}
        for name in model_names:
            if results[name]['classification']['accuracy'] == comparison['best_accuracy']:
                best_models['accuracy'] = name
            if results[name]['classification']['f1_score'] == comparison['best_f1']:
                best_models['f1'] = name
            if results[name]['regression']['center_error'] == comparison['lowest_center_error']:
                best_models['center_error'] = name
            if results[name]['regression']['angle_error'] == comparison['lowest_angle_error']:
                best_models['angle_error'] = name
        
        comparison['best_models'] = best_models
        
        return comparison
    
    def _collect_samples_for_visualization(self, xb, yb_cls, yb_reg, img_wh, logits, reg, all_samples):
        """Collect samples for best/worst visualization."""
        from ellipse_classifier.multi_ellipse_model import soft_dice_loss, create_ellipse_mask
        
        # Only collect ellipse samples
        ellipse_mask = (yb_cls == 1)
        if ellipse_mask.sum() == 0:
            return
            
        # Get ellipse samples
        sel_imgs = xb[ellipse_mask]
        sel_pred = reg[ellipse_mask]
        sel_tgt = yb_reg[ellipse_mask]
        sel_wh = img_wh[ellipse_mask]
        
        for i in range(sel_pred.shape[0]):
            try:
                # Create masks for predicted and ground truth ellipses
                pred_mask = create_ellipse_mask(sel_pred[i:i+1], device=sel_pred.device)[0]  # [H, W]
                gt_mask = create_ellipse_mask(sel_tgt[i:i+1], device=sel_pred.device)[0]  # [H, W]
                
                # Compute soft Dice loss (lower is better)
                dice_loss = soft_dice_loss(pred_mask.unsqueeze(0), gt_mask.unsqueeze(0))
                dice_score = 1.0 - dice_loss.item()  # Convert to score (higher is better)
                
                sample = {
                    "dice_score": dice_score,
                    "dice_loss": dice_loss.item(),
                    "img": sel_imgs[i].detach().cpu(),  # (C,H,W) in [0,1]
                    "pred": sel_pred[i].detach().cpu(),  # (6,)
                    "tgt": sel_tgt[i].detach().cpu(),  # (6,)
                    "wh": sel_wh[i].detach().cpu(),  # (2,)
                }
                all_samples.append(sample)
            except Exception as e:
                # Skip samples that fail to process
                continue
    
    def _process_collected_samples(self, all_samples):
        """Process collected samples to get best/worst samples."""
        if not all_samples:
            return {'best_samples': [], 'worst_samples': []}
        
        # Sort by dice score
        all_samples.sort(key=lambda x: x['dice_score'], reverse=True)
        
        # Get best and worst 5%
        n_samples = len(all_samples)
        n_best = max(1, int(n_samples * 0.05))
        n_worst = max(1, int(n_samples * 0.05))
        
        best_samples = all_samples[:n_best]
        worst_samples = all_samples[-n_worst:]
        
        return {
            'best_samples': best_samples,
            'worst_samples': worst_samples,
            'total_samples': n_samples
        }