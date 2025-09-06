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
    p = argparse.ArgumentParser(description="Simple evaluation script for ellipse classifier")
    p.add_argument("--manifest", required=True, help="Path to test manifest CSV")
    p.add_argument("--img-root", default=None, help="Root directory for images")
    p.add_argument("--ckpt", required=True, help="Path to model checkpoint")
    p.add_argument("--batch", type=int, default=128, help="Batch size")
    p.add_argument("--device", default=None, help="Device to use (cuda/cpu)")
    p.add_argument("--out", default="eval.json", help="Output file for results")
    args = p.parse_args()

    # Initialize evaluator
    evaluator = EllipseEvaluator(
        manifest_path=args.manifest,
        img_root=args.img_root,
        batch_size=args.batch,
        device=args.device
    )
    
    # Load model
    model_name = "model"
    evaluator.load_model(args.ckpt, model_name)
    
    # Evaluate
    results = evaluator.evaluate_model(model_name)
    
    # Save results
    save_json(args.out, results)
    
    # Print summary
    print(f"Evaluation Results:")
    print(f"  Accuracy: {results['classification']['accuracy']:.3f}")
    print(f"  Precision: {results['classification']['precision']:.3f}")
    print(f"  Recall: {results['classification']['recall']:.3f}")
    print(f"  F1-Score: {results['classification']['f1_score']:.3f}")
    if results['regression']:
        print(f"  Center Error: {results['regression']['center_error']:.2f}px")
        print(f"  Angle Error: {results['regression']['angle_error']:.1f}°")
    print(f"  Total Samples: {results['num_samples']}")
    print(f"  Ellipses: {results['num_ellipses']}")

if __name__ == "__main__":
    main()
