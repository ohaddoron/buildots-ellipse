#!/usr/bin/env python3
"""
Example script demonstrating comprehensive HTML report generation with highlighted metrics.

This script shows how to generate beautiful, comprehensive HTML reports that highlight
all the advanced metrics including shape overlap and contour geometry.
"""

import sys
from pathlib import Path

# Add the project root directory to Python path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ellipse_classifier.evaluate_models import main as generate_html_report

def main():
    """Generate comprehensive HTML report with highlighted metrics."""
    
    print("🎨 Comprehensive HTML Report Generation Example")
    print("=" * 60)
    
    # Example model configurations (adjust paths as needed)
    models = [
        "runs/baseline/lightning_logs/version_1/best.ckpt:Baseline Model:None",
        "runs/canny/lightning_logs/version_1/best.ckpt:Canny Edge Detection:canny",
        "runs/sobel/lightning_logs/version_1/best.ckpt:Sobel Edge Detection:sobel",
        "runs/adaptive_cleaning/lightning_logs/version_2/best.ckpt:Adaptive Cleaning:adaptive",
        "runs/multi/learned/lightning_logs/version_3/best.ckpt:Multi Learned:None",
        "runs/multi/largest/lightning_logs/version_3/best.ckpt:Multi Largest:None"
    ]
    
    # Dataset configuration
    manifest_path = "images/test_data.txt"  # Adjust path as needed
    img_root = "images"  # Adjust path as needed
    output_file = "comprehensive_evaluation_report.html"
    
    print(f"📊 Generating comprehensive HTML report for {len(models)} models")
    print(f"📄 Using manifest: {manifest_path}")
    print(f"🖼️  Image root: {img_root}")
    print(f"📄 Output file: {output_file}")
    print()
    
    # Set up command line arguments for the HTML report generator
    sys.argv = [
        "evaluate_models.py",
        "--models"] + models + [
        "--manifest", manifest_path,
        "--img-root", img_root,
        "--output", output_file,
        "--comprehensive",  # Use comprehensive metrics
        "--batch-size", "32",
        "--img-size", "224",
        "--num-workers", "4"
    ]
    
    print("🚀 Starting comprehensive evaluation and HTML report generation...")
    print("   This will include:")
    print("   ✅ Classification metrics (accuracy, precision, recall, F1, PR-AUC)")
    print("   ✅ Regression metrics (center error, axes error, angle error)")
    print("   ✅ Shape overlap metrics (Mask IoU/Dice)")
    print("   ✅ Contour geometry metrics (Chamfer distance)")
    print("   ✅ Best model highlighting")
    print("   ✅ Beautiful visual design")
    print()
    
    try:
        # Generate the comprehensive HTML report
        generate_html_report()
        
        print()
        print("✅ Comprehensive HTML report generated successfully!")
        print(f"📄 Report saved as: {output_file}")
        print()
        print("🎨 Report Features:")
        print("   🏆 Best model highlighting with green badges")
        print("   📊 Color-coded metric sections")
        print("   🎯 Classification metrics (green theme)")
        print("   📐 Regression metrics (orange theme)")
        print("   🔲 Shape overlap metrics (purple theme)")
        print("   📏 Contour geometry metrics (red theme)")
        print("   📈 Responsive design with gradients")
        print("   🎨 Modern card-based layout")
        print()
        print(f"🌐 Open {output_file} in your browser to view the report!")
        
    except Exception as e:
        print(f"❌ Error generating HTML report: {str(e)}")
        print()
        print("💡 Make sure:")
        print("   - Model checkpoint paths are correct")
        print("   - Manifest file exists and is accessible")
        print("   - Image root directory is correct")
        print("   - All dependencies are installed")

if __name__ == "__main__":
    main()