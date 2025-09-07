import os, sys, argparse
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

# add repo root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ellipse_classifier.data import EllipseDataset
from ellipse_classifier.model_lightning import EllipseLitModule
from ellipse_classifier.multi_ellipse_lightning import MultiEllipseLitModule


def main():
    p = argparse.ArgumentParser(description="Train ellipse detection model with configurable parameters")
    
    # Data and training setup
    p.add_argument("--train-manifest", required=True, help="Path to training manifest file")
    p.add_argument("--val-manifest", required=True, help="Path to validation manifest file")
    p.add_argument("--img-root", default=None, help="Root directory for images")
    p.add_argument("--batch", type=int, default=64, help="Batch size")
    p.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    p.add_argument("--wd", type=float, default=1e-4, help="Weight decay")
    p.add_argument("--outdir", default="runs", help="Output directory for logs and checkpoints")
    p.add_argument("--img-size", type=int, default=224, help="Image size for training")
    p.add_argument("--num-workers", type=int, default=4, help="Number of data loading workers")
    
    # Circle filtering options
    p.add_argument("--exclude-circles", action="store_true", 
                   help="Filter out near-circular ellipses from training data", default=False)
    p.add_argument("--circle-threshold", type=float, default=0.9,
                   help="Circularity threshold (min(a,b)/max(a,b) >= threshold = circle)")
    
    # Gradient cleaning options
    p.add_argument("--use-gradient-cleaning", action="store_true",
                   help="Apply gradient-based background cleaning to highlight edges")
    p.add_argument("--gradient-cleaning-method", 
                   choices=["sobel", "laplacian", "canny", "bilateral", "gaussian", "adaptive", "otsu"], 
                   default="canny", help="Method for gradient cleaning")
    
    # Model parameters
    p.add_argument("--model-type", choices=["single", "multi"], default="single",
                   help="Model type: 'single' for single ellipse detection, 'multi' for multi-ellipse with ranking")
    p.add_argument("--max-ellipses", type=int, default=3,
                   help="Maximum number of ellipses to detect (only for multi-ellipse model)")
    p.add_argument("--pretrained-backbone", action="store_true", default=True,
                   help="Use pretrained backbone (default: True)")
    p.add_argument("--no-pretrained-backbone", dest="pretrained_backbone", action="store_false",
                   help="Don't use pretrained backbone")
    
    # Loss function parameters
    p.add_argument("--lambda-reg", type=float, default=1.0, help="Regularization loss weight")
    p.add_argument("--w-center", type=float, default=1.0, help="Center loss weight")
    p.add_argument("--w-axes", type=float, default=1.0, help="Axes loss weight")
    p.add_argument("--w-angle", type=float, default=1.0, help="Angle loss weight")
    p.add_argument("--lambda-ranking", type=float, default=0.5, 
                   help="Ranking loss weight (only for multi-ellipse model)")
    p.add_argument("--use-huber", action="store_true", help="Use Huber loss instead of MSE")
    p.add_argument("--huber-delta", type=float, default=1.0, help="Huber loss delta parameter")
    p.add_argument("--eps", type=float, default=1e-8, help="Numerical stability epsilon")
    
    # Circularity weighting parameters
    p.add_argument("--circularity-weight", action="store_true", default=True,
                   help="Enable circularity-based angle loss weighting (default: True)")
    p.add_argument("--no-circularity-weight", dest="circularity_weight", action="store_false",
                   help="Disable circularity-based angle loss weighting")
    p.add_argument("--min-circularity-weight", type=float, default=0.1,
                   help="Minimum weight for circular ellipses")
    
    # Phase training parameters
    p.add_argument("--training-phase", choices=["phase1", "phase2"], default="phase1",
                   help="Training phase: phase1 (center+axes only) or phase2 (with angle)")
    p.add_argument("--angle-warmup-epochs", type=int, default=10,
                   help="Number of epochs to warmup angle loss in phase2")
    p.add_argument("--loss-circularity-threshold", type=float, default=0.9,
                   help="Circularity threshold for angle loss (separate from dataset filtering)")
    
    # Trainer parameters
    p.add_argument("--accelerator", default="auto", help="PyTorch Lightning accelerator")
    p.add_argument("--devices", type=int, default=None, help="Number of devices to use")
    p.add_argument("--log-every-n-steps", type=int, default=10, help="Logging frequency")
    p.add_argument("--monitor-metric", default="val/acc", help="Metric to monitor for checkpointing")
    p.add_argument("--monitor-mode", choices=["min", "max"], default="max", help="Monitor mode")
    p.add_argument("--save-top-k", type=int, default=1, help="Number of best checkpoints to save")
    
    # Early stopping parameters
    p.add_argument("--early-stopping", action="store_true", help="Enable early stopping")
    p.add_argument("--early-stopping-patience", type=int, default=10, 
                   help="Number of epochs to wait before stopping (default: 10)")
    p.add_argument("--early-stopping-min-delta", type=float, default=0.0,
                   help="Minimum change in monitored metric to qualify as improvement (default: 0.0)")
    p.add_argument("--early-stopping-monitor", default="val/acc", 
                   help="Metric to monitor for early stopping (default: val/acc)")
    p.add_argument("--early-stopping-mode", choices=["min", "max"], default="max",
                   help="Early stopping mode: min for loss, max for accuracy (default: max)")
    
    args = p.parse_args()

    # datasets & loaders
    train_ds = EllipseDataset(
        args.train_manifest, 
        img_root=args.img_root, 
        train=True,
        img_size=args.img_size,
        exclude_circles=args.exclude_circles, 
        circle_threshold=args.circle_threshold,
        use_gradient_cleaning=args.use_gradient_cleaning,
        gradient_cleaning_method=args.gradient_cleaning_method
    )
    val_ds = EllipseDataset(
        args.val_manifest, 
        img_root=args.img_root, 
        train=False,
        img_size=args.img_size,
        exclude_circles=args.exclude_circles, 
        circle_threshold=args.circle_threshold,
        use_gradient_cleaning=args.use_gradient_cleaning,
        gradient_cleaning_method=args.gradient_cleaning_method
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)

    # Lightning model with all parameters
    if args.model_type == "single":
        model = EllipseLitModule(
            lr=args.lr,
            weight_decay=args.wd,
            lambda_reg=args.lambda_reg,
            w_center=args.w_center,
            w_axes=args.w_axes,
            w_angle=args.w_angle,
            circularity_weight=args.circularity_weight,
            min_circularity_weight=args.min_circularity_weight,
            training_phase=args.training_phase,
            angle_warmup_epochs=args.angle_warmup_epochs,
            circularity_threshold=args.loss_circularity_threshold,
            pretrained_backbone=args.pretrained_backbone,
            use_huber=args.use_huber,
            huber_delta=args.huber_delta,
            eps=args.eps
        )
    elif args.model_type == "multi":
        model = MultiEllipseLitModule(
            lr=args.lr,
            weight_decay=args.wd,
            lambda_reg=args.lambda_reg,
            w_center=args.w_center,
            w_axes=args.w_axes,
            w_angle=args.w_angle,
            lambda_ranking=args.lambda_ranking,
            circularity_weight=args.circularity_weight,
            min_circularity_weight=args.min_circularity_weight,
            training_phase=args.training_phase,
            angle_warmup_epochs=args.angle_warmup_epochs,
            circularity_threshold=args.loss_circularity_threshold,
            pretrained_backbone=args.pretrained_backbone,
            max_ellipses=args.max_ellipses,
            use_huber=args.use_huber,
            huber_delta=args.huber_delta,
            eps=args.eps
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    # --- TensorBoard logger + useful callbacks ---
    logger = TensorBoardLogger(
        save_dir=args.outdir,  # base dir
        version=None  # let Lightning create version_0, or set a string to fix it
    )
    run_dir = logger.log_dir  # always use what the logger actually created

    ckpt = ModelCheckpoint(
        dirpath=run_dir,  # <<— checkpoints go in the SAME folder
        filename="best",  # checkpoint filename (no epoch in name, optional)
        save_top_k=args.save_top_k,
        monitor=args.monitor_metric,
        mode=args.monitor_mode
    )
    lrmon = LearningRateMonitor(logging_interval="step")
    
    # Early stopping callback (optional)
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

    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        default_root_dir=run_dir,  # Trainer's working dir = SAME folder
        accelerator=args.accelerator,
        devices=args.devices if args.devices is not None else (1 if torch.cuda.is_available() else None),
        log_every_n_steps=args.log_every_n_steps,
        logger=logger,
        callbacks=callbacks,
    )

    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
