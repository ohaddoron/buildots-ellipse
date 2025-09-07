#!/usr/bin/env python3
"""
Training script for ellipse detection models.
Uses the new configuration system for better parameter management.
"""

import argparse
import os
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from ellipse_classifier.data import EllipseDataset
from ellipse_classifier.unified_lightning import UnifiedEllipseLitModule
from ellipse_classifier.model import EllipseNet
from ellipse_classifier.multi_ellipse_model import MultiEllipseNet
from ellipse_classifier.config import TrainingConfig, ModelConfig, FilterConfig, validate_config
from ellipse_classifier.logger import setup_logging, get_logger
from ellipse_classifier.exceptions import ConfigurationError, TrainingError


def create_training_config_from_args(args) -> TrainingConfig:
    """Create TrainingConfig from command line arguments."""
    return TrainingConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        img_root=args.img_root,
        batch_size=args.batch,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.wd,
        outdir=args.outdir,
        img_size=args.img_size,
        num_workers=args.num_workers,
        lambda_reg=args.lambda_reg,
        w_center=args.w_center,
        w_axes=args.w_axes,
        w_angle=args.w_angle,
        lambda_ranking=args.lambda_ranking,
        use_huber=args.use_huber,
        huber_delta=args.huber_delta,
        eps=args.eps,
        circularity_weight=args.circularity_weight,
        min_circularity_weight=args.min_circularity_weight,
        circularity_threshold=args.circle_threshold
    )


def create_model_config_from_args(args) -> ModelConfig:
    """Create ModelConfig from command line arguments."""
    return ModelConfig(
        backbone="vgg16_bn",
        pretrained=args.pretrained_backbone,
        max_ellipses=args.max_ellipses,
        ranking_strategy=args.ranking_strategy
    )


def create_filter_config_from_args(args) -> FilterConfig:
    """Create FilterConfig from command line arguments."""
    return FilterConfig(
        use_gradient_cleaning=args.use_gradient_cleaning,
        gradient_cleaning_method=args.gradient_cleaning_method,
        exclude_circles=args.exclude_circles,
        circle_threshold=args.circle_threshold,
        auto_detect_filters=False
    )


def main():
    """Main training function using the new configuration system."""
    parser = argparse.ArgumentParser(description="Train ellipse detection model with configurable parameters")
    
    # Data and training setup
    parser.add_argument("--train-manifest", required=True, help="Path to training manifest file")
    parser.add_argument("--val-manifest", required=True, help="Path to validation manifest file")
    parser.add_argument("--img-root", default=None, help="Root directory for images")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--wd", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--outdir", default="runs", help="Output directory for logs and checkpoints")
    parser.add_argument("--img-size", type=int, default=224, help="Image size for training")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data loading workers")
    
    # Circle filtering options
    parser.add_argument("--exclude-circles", action="store_true", 
                       help="Filter out near-circular ellipses from training data", default=False)
    parser.add_argument("--circle-threshold", type=float, default=0.9,
                       help="Circularity threshold (min(a,b)/max(a,b) >= threshold = circle)")
    
    # Gradient cleaning options
    parser.add_argument("--use-gradient-cleaning", action="store_true",
                       help="Apply gradient-based background cleaning to highlight edges")
    parser.add_argument("--gradient-cleaning-method", 
                       choices=["sobel", "laplacian", "canny", "bilateral", "gaussian", "adaptive", "otsu"], 
                       default="canny", help="Method for gradient cleaning")
    
    # Model parameters
    parser.add_argument("--model-type", choices=["single", "multi"], default="single",
                       help="Model type: 'single' for single ellipse detection, 'multi' for multi-ellipse with ranking")
    parser.add_argument("--max-ellipses", type=int, default=3,
                       help="Maximum number of ellipses to detect (only for multi-ellipse model)")
    parser.add_argument("--pretrained-backbone", action="store_true", default=True,
                       help="Use pretrained backbone (default: True)")
    parser.add_argument("--no-pretrained-backbone", dest="pretrained_backbone", action="store_false",
                       help="Don't use pretrained backbone")
    
    # Loss function parameters
    parser.add_argument("--lambda-reg", type=float, default=1.0, help="Regularization loss weight")
    parser.add_argument("--w-center", type=float, default=1.0, help="Center loss weight")
    parser.add_argument("--w-axes", type=float, default=1.0, help="Axes loss weight")
    parser.add_argument("--w-angle", type=float, default=1.0, help="Angle loss weight")
    parser.add_argument("--lambda-ranking", type=float, default=0.5, 
                       help="Ranking loss weight (only for multi-ellipse model)")
    parser.add_argument("--ranking-strategy", 
                       choices=["learned", "largest", "smallest", "most_circular", "least_circular", "first", "random"],
                       default="learned",
                       help="Ranking strategy for multi-ellipse model: learned (trainable), largest, smallest, most_circular, least_circular, first, or random")
    parser.add_argument("--use-huber", action="store_true", help="Use Huber loss instead of MSE")
    parser.add_argument("--huber-delta", type=float, default=1.0, help="Huber loss delta parameter")
    parser.add_argument("--eps", type=float, default=1e-8, help="Numerical stability epsilon")
    
    # Circularity weighting parameters
    parser.add_argument("--circularity-weight", action="store_true", default=True,
                       help="Enable circularity-based angle loss weighting (default: True)")
    parser.add_argument("--no-circularity-weight", dest="circularity_weight", action="store_false",
                       help="Disable circularity-based angle loss weighting")
    parser.add_argument("--min-circularity-weight", type=float, default=0.1,
                       help="Minimum weight for circular ellipses")
    
    # Phase training parameters
    parser.add_argument("--training-phase", choices=["phase1", "phase2"], default="phase1",
                       help="Training phase: phase1 (center+axes only) or phase2 (with angle)")
    parser.add_argument("--angle-warmup-epochs", type=int, default=10,
                       help="Number of epochs to warmup angle loss in phase2")
    parser.add_argument("--loss-circularity-threshold", type=float, default=0.9,
                       help="Circularity threshold for angle loss (separate from dataset filtering)")
    
    # Trainer parameters
    parser.add_argument("--accelerator", default="auto", help="PyTorch Lightning accelerator")
    parser.add_argument("--devices", type=int, default=None, help="Number of devices to use")
    parser.add_argument("--log-every-n-steps", type=int, default=10, help="Logging frequency")
    parser.add_argument("--monitor-metric", default="val/acc", help="Metric to monitor for checkpointing")
    parser.add_argument("--monitor-mode", choices=["min", "max"], default="max", help="Monitor mode")
    parser.add_argument("--save-top-k", type=int, default=1, help="Number of best checkpoints to save")
    
    # Early stopping parameters
    parser.add_argument("--early-stopping", action="store_true", help="Enable early stopping")
    parser.add_argument("--early-stopping-patience", type=int, default=10, 
                       help="Number of epochs to wait before stopping (default: 10)")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0,
                       help="Minimum change in monitored metric to qualify as improvement (default: 0.0)")
    parser.add_argument("--early-stopping-monitor", default="val/acc", 
                       help="Metric to monitor for early stopping (default: val/acc)")
    parser.add_argument("--early-stopping-mode", choices=["min", "max"], default="max",
                       help="Early stopping mode: min for loss, max for accuracy (default: max)")
    
    args = parser.parse_args()
    
    # Setup logging
    log_dir = Path(args.outdir) / "logs"
    setup_logging(log_dir)
    logger = get_logger("training")
    
    try:
        # Create configurations
        training_config = create_training_config_from_args(args)
        model_config = create_model_config_from_args(args)
        filter_config = create_filter_config_from_args(args)
        
        # Validate configurations
        validate_config(training_config)
        validate_config(model_config)
        validate_config(filter_config)
        
        logger.info("🚀 Starting training with new configuration system")
        logger.info(f"📊 Training config: {training_config}")
        logger.info(f"🏗️ Model config: {model_config}")
        logger.info(f"🔧 Filter config: {filter_config}")
        
        # Run training
        run_training(training_config, model_config, filter_config, args)
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise


def run_training(training_config: TrainingConfig, model_config: ModelConfig, 
                filter_config: FilterConfig, args) -> None:
    """Run the actual training process."""
    logger = get_logger("training")
    
    # Create datasets
    logger.info("📊 Creating datasets...")
    train_ds = EllipseDataset(
        training_config.train_manifest, 
        img_root=training_config.img_root, 
        train=True,
        img_size=training_config.img_size,
        exclude_circles=filter_config.exclude_circles, 
        circle_threshold=filter_config.circle_threshold,
        use_gradient_cleaning=filter_config.use_gradient_cleaning,
        gradient_cleaning_method=filter_config.gradient_cleaning_method
    )
    val_ds = EllipseDataset(
        training_config.val_manifest, 
        img_root=training_config.img_root, 
        train=False,
        img_size=training_config.img_size,
        exclude_circles=filter_config.exclude_circles, 
        circle_threshold=filter_config.circle_threshold,
        use_gradient_cleaning=filter_config.use_gradient_cleaning,
        gradient_cleaning_method=filter_config.gradient_cleaning_method
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_ds, 
        batch_size=training_config.batch_size, 
        shuffle=True, 
        num_workers=training_config.num_workers
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=training_config.batch_size, 
        shuffle=False, 
        num_workers=training_config.num_workers
    )

    # Create network based on model type
    logger.info(f"🏗️ Creating {args.model_type} model...")
    if args.model_type == "single":
        network = EllipseNet(pretrained=model_config.pretrained)
    elif args.model_type == "multi":
        network = MultiEllipseNet(
            pretrained=model_config.pretrained, 
            max_ellipses=model_config.max_ellipses, 
            ranking_strategy=model_config.ranking_strategy
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    # Create Unified Lightning model
    logger.info("⚡ Creating Lightning module...")
    model = UnifiedEllipseLitModule(
        network=network,
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        lambda_reg=training_config.lambda_reg,
        w_center=training_config.w_center,
        w_axes=training_config.w_axes,
        w_angle=training_config.w_angle,
        circularity_weight=training_config.circularity_weight,
        min_circularity_weight=training_config.min_circularity_weight,
        training_phase=training_config.training_phase,
        angle_warmup_epochs=training_config.angle_warmup_epochs,
        circularity_threshold=training_config.circularity_threshold,
        use_huber=training_config.use_huber,
        huber_delta=training_config.huber_delta,
        eps=training_config.eps,
        lambda_ranking=training_config.lambda_ranking,
        max_ellipses=model_config.max_ellipses
    )

    # Setup TensorBoard logger and callbacks
    logger.info("📊 Setting up TensorBoard logger and callbacks...")
    tb_logger = TensorBoardLogger(
        save_dir=training_config.outdir,
        version=None  # let Lightning create version_0
    )
    run_dir = tb_logger.log_dir

    # Model checkpoint callback
    ckpt = ModelCheckpoint(
        dirpath=run_dir,
        filename="best",
        save_top_k=args.save_top_k,
        monitor=args.monitor_metric,
        mode=args.monitor_mode,
        verbose=True
    )
    
    # Learning rate monitor
    lrmon = LearningRateMonitor(logging_interval="step")
    
    # Setup callbacks
    callbacks = [ckpt, lrmon]
    if args.early_stopping:
        early_stop = EarlyStopping(
            monitor=args.early_stopping_monitor,
            mode=args.early_stopping_mode,
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
            verbose=True
        )
        callbacks.append(early_stop)
        logger.info("⏹️ Early stopping enabled")

    # Create trainer
    logger.info("🏃 Creating PyTorch Lightning trainer...")
    trainer = pl.Trainer(
        max_epochs=training_config.epochs,
        default_root_dir=run_dir,
        accelerator=args.accelerator,
        devices=args.devices if args.devices is not None else (1 if torch.cuda.is_available() else None),
        log_every_n_steps=args.log_every_n_steps,
        logger=tb_logger,
        callbacks=callbacks,
    )

    # Start training
    logger.info("🚀 Starting training...")
    trainer.fit(model, train_loader, val_loader)
    logger.info("✅ Training completed successfully!")


if __name__ == "__main__":
    main()
