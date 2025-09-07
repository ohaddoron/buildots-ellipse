#!/usr/bin/env python3
"""
Example script demonstrating comprehensive evaluation using Lightning's test step.

This script shows how to use the comprehensive metrics that are now integrated
directly into the EllipseLitModule, making them available during training,
validation, and testing.
"""

import sys
from pathlib import Path
import pytorch_lightning as pl

# Add the project root directory to Python path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ellipse_classifier.model_lightning import EllipseLitModule
from ellipse_classifier.data import EllipseDataset
from torch.utils.data import DataLoader

def main():
    """Run comprehensive evaluation using Lightning's test step."""
    
    print("⚡ Comprehensive Ellipse Detection Evaluation with Lightning")
    print("=" * 70)
    
    # Example model configuration
    checkpoint_path = "runs/baseline/lightning_logs/version_0/best.ckpt"  # Adjust path as needed
    manifest_path = "images/test_data.txt"  # Adjust path as needed
    img_root = "images"  # Adjust path as needed
    
    print(f"📦 Loading model from: {checkpoint_path}")
    print(f"📄 Using manifest: {manifest_path}")
    print(f"🖼️  Image root: {img_root}")
    print()
    
    # Load the Lightning model
    try:
        model = EllipseLitModule.load_from_checkpoint(checkpoint_path)
        print("✅ Model loaded successfully!")
        
        # Enable comprehensive metrics (they're enabled by default)
        model.use_comprehensive_metrics = True
        print("📊 Comprehensive metrics enabled")
        
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return
    
    # Initialize dataset and dataloader
    print("📈 Initializing dataset...")
    try:
        dataset = EllipseDataset(
            manifest_path=manifest_path,
            img_root=img_root,
            train=False,
            img_size=224
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4
        )
        
        print(f"   Total samples: {len(dataset)}")
        ellipse_count = sum(1 for _, label, _, _ in dataset if label == 1)
        line_count = len(dataset) - ellipse_count
        print(f"   Ellipse samples: {ellipse_count}")
        print(f"   Line samples: {line_count}")
        print()
        
    except Exception as e:
        print(f"❌ Error initializing dataset: {str(e)}")
        return
    
    # Create trainer for test evaluation
    print("🚀 Setting up Lightning trainer...")
    trainer = pl.Trainer(
        accelerator='gpu' if pl.utilities.device_parser.determine_root_gpu_device() else 'cpu',
        devices=1,
        logger=False,  # No TensorBoard logging for test
        enable_checkpointing=False,
        enable_progress_bar=True,
        enable_model_summary=False
    )
    
    # Run test evaluation with comprehensive metrics
    print("🧪 Running test evaluation with comprehensive metrics...")
    print("   (This includes shape overlap and contour geometry metrics)")
    print()
    
    try:
        test_results = trainer.test(model, dataloader)
        print("✅ Test evaluation completed!")
        print()
        
        # Get comprehensive metrics from the model
        comprehensive_results = model.get_comprehensive_metrics()
        
        if comprehensive_results:
            print("📊 COMPREHENSIVE EVALUATION RESULTS")
            print("=" * 50)
            
            # Classification metrics
            cls_metrics = comprehensive_results['classification']
            print(f"\n📈 Classification Metrics:")
            print(f"   Accuracy: {cls_metrics['accuracy']*100:.1f}%")
            print(f"   Balanced Accuracy: {cls_metrics['balanced_accuracy']*100:.1f}%")
            print(f"   Precision (macro): {cls_metrics['precision_macro']:.3f}")
            print(f"   Recall (macro): {cls_metrics['recall_macro']:.3f}")
            print(f"   F1 Score (macro): {cls_metrics['f1_macro']:.3f}")
            print(f"   PR-AUC: {cls_metrics['pr_auc']:.3f}")
            
            # Per-class metrics
            print(f"   Precision - Line: {cls_metrics['precision_per_class']['line']:.3f}")
            print(f"   Precision - Ellipse: {cls_metrics['precision_per_class']['ellipse']:.3f}")
            print(f"   Recall - Line: {cls_metrics['recall_per_class']['line']:.3f}")
            print(f"   Recall - Ellipse: {cls_metrics['recall_per_class']['ellipse']:.3f}")
            
            # Regression metrics (only for ellipse samples)
            if comprehensive_results.get('regression') and comprehensive_results['regression']['center_mae_px'] > 0:
                reg_metrics = comprehensive_results['regression']
                print(f"\n🎯 Regression Metrics (Ellipse samples only):")
                print(f"   Center MAE (px): {reg_metrics['center_mae_px']:.1f}")
                print(f"   Normalized Center MAE: {reg_metrics['normalized_center_mae']:.3f}")
                print(f"   Angle MAE (deg): {reg_metrics['angle_mae_deg']:.1f}")
                print(f"   Axis A Error (%): {reg_metrics['axes_a_rel_error_pct']:.1f}")
                print(f"   Axis B Error (%): {reg_metrics['axes_b_rel_error_pct']:.1f}")
                print(f"   Mean Axis Error (%): {reg_metrics['axes_rel_error_mean_pct']:.1f}")
                
                # Ellipse shape analysis
                print(f"   Regular ellipses: {reg_metrics['num_regular_ellipses']}")
                print(f"   Almost circles: {reg_metrics['num_almost_circles']}")
                print(f"   Near circles: {reg_metrics['num_near_circles']}")
                
                if reg_metrics['num_regular_ellipses'] > 0:
                    print(f"   Angle MAE (regular ellipses): {reg_metrics['angle_mae_deg_regular_ellipses']:.1f}°")
                if reg_metrics['num_almost_circles'] > 0:
                    print(f"   Angle MAE (almost circles): {reg_metrics['angle_mae_deg_almost_circles']:.1f}°")
            
            # Shape overlap metrics
            if comprehensive_results.get('shape_overlap') and comprehensive_results['shape_overlap']['mask_iou_mean'] > 0:
                shape_metrics = comprehensive_results['shape_overlap']
                print(f"\n🔲 Shape Overlap Metrics:")
                print(f"   Mask IoU: {shape_metrics['mask_iou_mean']:.3f} ± {shape_metrics['mask_iou_std']:.3f}")
                print(f"   Mask Dice: {shape_metrics['mask_dice_mean']:.3f} ± {shape_metrics['mask_dice_std']:.3f}")
            
            # Contour geometry metrics
            if comprehensive_results.get('contour_geometry') and comprehensive_results['contour_geometry']['chamfer_distance_mean'] > 0:
                contour_metrics = comprehensive_results['contour_geometry']
                print(f"\n📐 Contour Geometry Metrics:")
                print(f"   Chamfer Distance: {contour_metrics['chamfer_distance_mean']:.2f} ± {contour_metrics['chamfer_distance_std']:.2f}")
            
            # Dataset info
            dataset_info = comprehensive_results.get('dataset_info', {})
            print(f"\n📊 Dataset Info:")
            print(f"   Total samples: {dataset_info.get('total_samples', 0)}")
            print(f"   Ellipse samples: {dataset_info.get('ellipse_samples', 0)}")
            print(f"   Line samples: {dataset_info.get('line_samples', 0)}")
            
        else:
            print("⚠️  No comprehensive metrics available")
        
        # Also show Lightning's test results
        if test_results:
            print(f"\n⚡ Lightning Test Results:")
            for key, value in test_results[0].items():
                if isinstance(value, (int, float)):
                    print(f"   {key}: {value:.4f}")
        
    except Exception as e:
        print(f"❌ Error during test evaluation: {str(e)}")
        return
    
    print(f"\n✅ Comprehensive evaluation completed!")
    print(f"📊 All metrics are now integrated into the Lightning model")

if __name__ == "__main__":
    main()