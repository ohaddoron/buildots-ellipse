#!/usr/bin/env python3
"""
Example script demonstrating comprehensive evaluation with all requested metrics.

This script shows how to use the new comprehensive evaluation pipeline that includes:
A) Classification metrics (accuracy, balanced accuracy, precision, recall, F1, PR-AUC)
B) Ellipse regression metrics (center error, axes error, angle error)
C) Shape overlap metrics (Mask IoU/Dice)
D) Contour geometry metrics (Chamfer distance)
"""

import sys
from pathlib import Path

# Add the project root directory to Python path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ellipse_classifier.lightning_evaluator import LightningEllipseEvaluator

def main():
    """Run comprehensive evaluation example."""
    
    print("🚀 Comprehensive Ellipse Detection Evaluation Example")
    print("=" * 60)
    
    # Example model configurations with filter information in descriptions
    models = [
        "runs/baseline/lightning_logs/version_1/best.ckpt:Baseline Model:None",
        "runs/canny/lightning_logs/version_1/best.ckpt:Canny Edge Detection:canny",
        "runs/sobel/lightning_logs/version_1/best.ckpt:Sobel Edge Detection:sobel",
        "runs/adaptive_cleaning/lightning_logs/version_2/best.ckpt:Adaptive Cleaning:adaptive"
    ]
    
    # Dataset configuration
    manifest_path = "images/test_data.txt"  # Adjust path as needed
    img_root = "images"  # Adjust path as needed
    
    print(f"📊 Evaluating {len(models)} models")
    print(f"📄 Using manifest: {manifest_path}")
    print(f"🖼️  Image root: {img_root}")
    print()
    print("🔍 Auto-detection enabled: Filter configuration will be automatically")
    print("   detected from each model's checkpoint and applied during evaluation.")
    print()
    
    # Initialize comprehensive evaluator with auto-detection enabled
    print("⚡ Initializing comprehensive evaluator with auto-detection...")
    evaluator = LightningEllipseEvaluator(
        manifest_path=manifest_path,
        img_root=img_root,
        batch_size=32,
        img_size=224,
        num_workers=4,
        device=None,  # Auto-detect
        compute_shape_metrics=True,  # Enable shape overlap metrics
        # Filter configuration - will be auto-detected from model checkpoints
        use_gradient_cleaning=False,  # Default, will be overridden by auto-detection
        gradient_cleaning_method="sobel",  # Default, will be overridden by auto-detection
        exclude_circles=False,  # Default, will be overridden by auto-detection
        circle_threshold=0.9,  # Default, will be overridden by auto-detection
        auto_detect_filters=True  # Enable automatic filter detection
    )
    
    print(f"📈 Dataset info:")
    print(f"   Total samples: {len(evaluator.dataset)}")
    ellipse_count = sum(1 for _, label, _, _ in evaluator.dataset if label == 1)
    line_count = len(evaluator.dataset) - ellipse_count
    print(f"   Ellipse samples: {ellipse_count}")
    print(f"   Line samples: {line_count}")
    print()
    
    # Load and evaluate models
    results = {}
    for i, model_spec in enumerate(models, 1):
        if ':' in model_spec:
            parts = model_spec.split(':')
            model_path = parts[0]
            model_name = ':'.join(parts[1:])  # Join all parts after the first colon
        else:
            model_path = model_spec
            model_name = f"Model_{i}"
        
        print(f"📦 Loading model {i}/{len(models)}: {model_name}")
        print(f"   Checkpoint: {model_path}")
        
        try:
            evaluator.load_model(model_path, model_name)
            print(f"🚀 Running comprehensive evaluation...")
            
            # Use comprehensive metrics (default)
            results[model_name] = evaluator.evaluate_model(
                model_name, 
                use_comprehensive_metrics=True
            )
            
            print(f"✅ {model_name} completed!")
            print()
            
        except Exception as e:
            print(f"❌ Error evaluating {model_name}: {str(e)}")
            print()
            continue
    
    if not results:
        print("❌ No models were successfully evaluated!")
        return
    
    # Print comprehensive results summary
    print("📊 COMPREHENSIVE EVALUATION RESULTS")
    print("=" * 60)
    
    for model_name, result in results.items():
        print(f"\n🔍 {model_name}")
        print("-" * 40)
        
        # Classification metrics
        cls = result['classification']
        print(f"📈 Classification Metrics:")
        print(f"   Accuracy: {cls['accuracy']*100:.1f}%")
        print(f"   Balanced Accuracy: {cls['balanced_accuracy']*100:.1f}%")
        print(f"   Precision (macro): {cls['precision_macro']:.3f}")
        print(f"   Recall (macro): {cls['recall_macro']:.3f}")
        print(f"   F1 Score (macro): {cls['f1_macro']:.3f}")
        print(f"   PR-AUC: {cls['pr_auc']:.3f}")
        
        # Per-class metrics
        print(f"   Precision - Line: {cls['precision_per_class']['line']:.3f}")
        print(f"   Precision - Ellipse: {cls['precision_per_class']['ellipse']:.3f}")
        print(f"   Recall - Line: {cls['recall_per_class']['line']:.3f}")
        print(f"   Recall - Ellipse: {cls['recall_per_class']['ellipse']:.3f}")
        
        # Regression metrics (only for ellipse samples)
        if result.get('regression') and result['regression']['center_mae_px'] > 0:
            reg = result['regression']
            print(f"\n🎯 Regression Metrics (Ellipse samples only):")
            print(f"   Center MAE (px): {reg['center_mae_px']:.1f}")
            print(f"   Normalized Center MAE: {reg['normalized_center_mae']:.3f}")
            print(f"   Angle MAE (deg): {reg['angle_mae_deg']:.1f}")
            print(f"   Axis A Error (%): {reg['axes_a_rel_error_pct']:.1f}")
            print(f"   Axis B Error (%): {reg['axes_b_rel_error_pct']:.1f}")
            print(f"   Mean Axis Error (%): {reg['axes_rel_error_mean_pct']:.1f}")
            
            # Ellipse shape analysis
            print(f"   Regular ellipses: {reg['num_regular_ellipses']}")
            print(f"   Almost circles: {reg['num_almost_circles']}")
            print(f"   Near circles: {reg['num_near_circles']}")
            
            if reg['num_regular_ellipses'] > 0:
                print(f"   Angle MAE (regular ellipses): {reg['angle_mae_deg_regular_ellipses']:.1f}°")
            if reg['num_almost_circles'] > 0:
                print(f"   Angle MAE (almost circles): {reg['angle_mae_deg_almost_circles']:.1f}°")
        
        # Shape overlap metrics
        if result.get('shape_overlap') and result['shape_overlap']['mask_iou_mean'] > 0:
            shape = result['shape_overlap']
            print(f"\n🔲 Shape Overlap Metrics:")
            print(f"   Mask IoU: {shape['mask_iou_mean']:.3f} ± {shape['mask_iou_std']:.3f}")
            print(f"   Mask Dice: {shape['mask_dice_mean']:.3f} ± {shape['mask_dice_std']:.3f}")
        
        # Contour geometry metrics
        if result.get('contour_geometry') and result['contour_geometry']['chamfer_distance_mean'] > 0:
            contour = result['contour_geometry']
            print(f"\n📐 Contour Geometry Metrics:")
            print(f"   Chamfer Distance: {contour['chamfer_distance_mean']:.2f} ± {contour['chamfer_distance_std']:.2f}")
    
    # Find and display best models
    print(f"\n🏆 BEST MODELS")
    print("=" * 60)
    
    # Classification
    best_accuracy = max(results.items(), key=lambda x: x[1]['classification']['accuracy'])
    best_f1 = max(results.items(), key=lambda x: x[1]['classification']['f1_macro'])
    best_pr_auc = max(results.items(), key=lambda x: x[1]['classification']['pr_auc'])
    
    print(f"🥇 Best Accuracy: {best_accuracy[0]} ({best_accuracy[1]['classification']['accuracy']*100:.1f}%)")
    print(f"🥇 Best F1 Score: {best_f1[0]} ({best_f1[1]['classification']['f1_macro']:.3f})")
    print(f"🥇 Best PR-AUC: {best_pr_auc[0]} ({best_pr_auc[1]['classification']['pr_auc']:.3f})")
    
    # Regression (if available)
    if any(r.get('regression', {}).get('center_mae_px', 0) > 0 for r in results.values()):
        best_center = min(results.items(), key=lambda x: x[1].get('regression', {}).get('center_mae_px', float('inf')))
        best_angle = min(results.items(), key=lambda x: x[1].get('regression', {}).get('angle_mae_deg', float('inf')))
        
        print(f"🥇 Best Center Error: {best_center[0]} ({best_center[1]['regression']['center_mae_px']:.1f} px)")
        print(f"🥇 Best Angle Error: {best_angle[0]} ({best_angle[1]['regression']['angle_mae_deg']:.1f}°)")
    
    # Shape overlap (if available)
    if any(r.get('shape_overlap', {}).get('mask_iou_mean', 0) > 0 for r in results.values()):
        best_iou = max(results.items(), key=lambda x: x[1].get('shape_overlap', {}).get('mask_iou_mean', 0))
        print(f"🥇 Best Mask IoU: {best_iou[0]} ({best_iou[1]['shape_overlap']['mask_iou_mean']:.3f})")
    
    print(f"\n✅ Comprehensive evaluation completed!")
    print(f"📊 Evaluated {len(results)} models with all requested metrics")

if __name__ == "__main__":
    main()