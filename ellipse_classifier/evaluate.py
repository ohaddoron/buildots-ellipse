import argparse
import os
import sys
from pathlib import Path

# Add the current directory to Python path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

try:
    from .evaluator import EllipseEvaluator
    from .utils import save_json
except ImportError:
    from evaluator import EllipseEvaluator
    from utils import save_json

def main():
    p = argparse.ArgumentParser(description="Comprehensive evaluation script for ellipse classifier")
    p.add_argument("--manifest", required=True, help="Path to test manifest CSV")
    p.add_argument("--img-root", default=None, help="Root directory for images")
    p.add_argument("--ckpt", required=True, help="Path to Lightning checkpoint (.ckpt)")
    p.add_argument("--batch", type=int, default=128, help="Batch size")
    p.add_argument("--device", default=None, help="Device to use (cuda/cpu)")
    p.add_argument("--out", default="eval.json", help="Output file for results")
    p.add_argument("--comprehensive", action="store_true", default=True, 
                   help="Use comprehensive metrics (default)")
    p.add_argument("--lightning-only", action="store_true", 
                   help="Use only Lightning's built-in metrics")
    p.add_argument("--no-shape-metrics", action="store_true", 
                   help="Skip expensive shape overlap metrics")
    args = p.parse_args()

    # Determine evaluation type
    use_comprehensive = args.comprehensive and not args.lightning_only
    
    eval_type = "comprehensive" if use_comprehensive else "lightning"
    print(f"⚡ Using {eval_type} evaluation...")
    
    # Initialize Lightning-based evaluator
    evaluator = EllipseEvaluator(
        manifest_path=args.manifest,
        img_root=args.img_root,
        batch_size=args.batch,
        device=args.device,
        compute_shape_metrics=not args.no_shape_metrics
    )
    
    # Load Lightning model
    model_name = "model"
    print(f"📦 Loading Lightning checkpoint: {args.ckpt}")
    evaluator.load_model(args.ckpt, model_name)
    
    # Run evaluation
    print(f"🚀 Running {eval_type} evaluation...")
    results = evaluator.evaluate_model(model_name, use_comprehensive_metrics=use_comprehensive)
    
    # Save results
    save_json(args.out, results)
    
    # Print summary
    print(f"\n📊 Evaluation Results:")
    print(f"  Accuracy: {results['classification']['accuracy']:.3f}")
    print(f"  Precision: {results['classification']['precision']:.3f}")
    print(f"  Recall: {results['classification']['recall']:.3f}")
    print(f"  F1-Score: {results['classification']['f1_score']:.3f}")
    if results['regression']:
        print(f"  Center Error: {results['regression']['center_error']:.2f}px")
        print(f"  Angle Error: {results['regression']['angle_error']:.1f}°")
    print(f"  Total Samples: {results['num_samples']}")
    print(f"  Ellipses: {results['num_ellipses']}")
    
    # Show Lightning-specific metrics if available
    if 'lightning_metrics' in results:
        print(f"\n⚡ Lightning Metrics:")
        for key, value in results['lightning_metrics'].items():
            if key.startswith('val/'):
                print(f"  {key}: {value:.3f}")
    
    print(f"\n💾 Results saved to: {args.out}")

if __name__ == "__main__":
    main()
