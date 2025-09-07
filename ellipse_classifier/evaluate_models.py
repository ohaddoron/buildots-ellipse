#!/usr/bin/env python3
"""
Comprehensive evaluation pipeline for ellipse detection models using PyTorch Lightning.
Generates HTML report comparing multiple models with rich visualizations.
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt

try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
import warnings
from datetime import datetime

from ellipse_classifier.lightning_evaluator import LightningEllipseEvaluator

warnings.filterwarnings('ignore')


def generate_html_report(results: Dict[str, Dict], output_path: str, dataset_info: Dict = None):
    """
    Generate a comprehensive HTML report with model comparison.
    Supports both Lightning and comprehensive metrics.
    
    Args:
        results: Dictionary mapping model names to their evaluation results
        output_path: Path to save the HTML report
        dataset_info: Optional dataset information
    """

    # Check if we have comprehensive metrics
    has_comprehensive = any('classification' in result and 'balanced_accuracy' in result['classification']
                            for result in results.values())

    if has_comprehensive:
        return _generate_comprehensive_html_report(results, output_path, dataset_info)
    else:
        return _generate_lightning_html_report(results, output_path, dataset_info)


def _generate_comprehensive_html_report(results: Dict[str, Dict], output_path: str, dataset_info: Dict):
    """Generate HTML report for comprehensive metrics."""

    # Create summary table data
    summary_data = []
    for model_name, result in results.items():
        row = {
            'Model': model_name,
            'Accuracy (%)': f"{result['classification']['accuracy'] * 100:.1f}",
            'Balanced Acc (%)': f"{result['classification']['balanced_accuracy'] * 100:.1f}",
            'F1 Score': f"{result['classification']['f1_macro']:.3f}",
            'Precision': f"{result['classification']['precision_macro']:.3f}",
            'Recall': f"{result['classification']['recall_macro']:.3f}",
            'PR-AUC': f"{result['classification']['pr_auc']:.3f}"
        }

        # Add regression metrics if available
        if result.get('regression') and result['regression']['center_mae_px'] > 0:
            row.update({
                'Center MAE (px)': f"{result['regression']['center_mae_px']:.1f}",
                'Norm Center MAE': f"{result['regression']['normalized_center_mae']:.3f}",
                'Angle MAE (°)': f"{result['regression']['angle_mae_deg']:.1f}",
                'Axis A Error (%)': f"{result['regression']['axes_a_rel_error_pct']:.1f}",
                'Axis B Error (%)': f"{result['regression']['axes_b_rel_error_pct']:.1f}",
                'Mean Axis Error (%)': f"{result['regression']['axes_rel_error_mean_pct']:.1f}"
            })
        else:
            row.update({
                'Center MAE (px)': 'N/A',
                'Norm Center MAE': 'N/A',
                'Angle MAE (°)': 'N/A',
                'Axis A Error (%)': 'N/A',
                'Axis B Error (%)': 'N/A',
                'Mean Axis Error (%)': 'N/A'
            })

        # Add shape overlap metrics if available
        if result.get('shape_overlap') and result['shape_overlap']['mask_iou_mean'] > 0:
            row.update({
                'Mask IoU': f"{result['shape_overlap']['mask_iou_mean']:.3f}",
                'Mask Dice': f"{result['shape_overlap']['mask_dice_mean']:.3f}"
            })
        else:
            row.update({
                'Mask IoU': 'N/A',
                'Mask Dice': 'N/A'
            })

        # Add contour geometry metrics if available
        if result.get('contour_geometry') and result['contour_geometry']['chamfer_distance_mean'] > 0:
            row.update({
                'Chamfer Dist': f"{result['contour_geometry']['chamfer_distance_mean']:.2f}"
            })
        else:
            row.update({
                'Chamfer Dist': 'N/A'
            })

        summary_data.append(row)

    # Find best models
    best_accuracy = max(results.items(), key=lambda x: x[1]['classification']['accuracy'])
    best_f1 = max(results.items(), key=lambda x: x[1]['classification']['f1_macro'])
    best_pr_auc = max(results.items(), key=lambda x: x[1]['classification']['pr_auc'])

    best_center_error = None
    best_angle_error = None
    best_iou = None
    if any(r.get('regression', {}).get('center_mae_px', 0) > 0 for r in results.values()):
        best_center_error = min(results.items(),
                                key=lambda x: x[1].get('regression', {}).get('center_mae_px', float('inf')))
        best_angle_error = min(results.items(),
                               key=lambda x: x[1].get('regression', {}).get('angle_mae_deg', float('inf')))

    if any(r.get('shape_overlap', {}).get('mask_iou_mean', 0) > 0 for r in results.values()):
        best_iou = max(results.items(), key=lambda x: x[1].get('shape_overlap', {}).get('mask_iou_mean', 0))

    # Generate comprehensive HTML content
    return _generate_comprehensive_html_content(results, summary_data, best_accuracy, best_f1, best_pr_auc,
                                                best_center_error, best_angle_error, best_iou, dataset_info,
                                                output_path)


def _generate_comprehensive_html_content(results: Dict[str, Dict], summary_data: List[Dict],
                                         best_accuracy, best_f1, best_pr_auc, best_center_error,
                                         best_angle_error, best_iou, dataset_info: Dict, output_path: str):
    """Generate comprehensive HTML content with highlighted metrics."""

    # Create summary table HTML
    table_headers = list(summary_data[0].keys()) if summary_data else []
    table_rows = []

    for row in summary_data:
        model_name = row['Model']
        html_row = f"<tr>"
        for header in table_headers:
            value = row[header]
            # Highlight best values
            if header == 'Accuracy (%)' and model_name == best_accuracy[0]:
                value = f'<span class="best-value">{value}</span>'
            elif header == 'F1 Score' and model_name == best_f1[0]:
                value = f'<span class="best-value">{value}</span>'
            elif header == 'PR-AUC' and model_name == best_pr_auc[0]:
                value = f'<span class="best-value">{value}</span>'
            elif header == 'Center MAE (px)' and best_center_error and model_name == best_center_error[0]:
                value = f'<span class="best-value">{value}</span>'
            elif header == 'Angle MAE (°)' and best_angle_error and model_name == best_angle_error[0]:
                value = f'<span class="best-value">{value}</span>'
            elif header == 'Mask IoU' and best_iou and model_name == best_iou[0]:
                value = f'<span class="best-value">{value}</span>'

            html_row += f"<td>{value}</td>"
        html_row += "</tr>"
        table_rows.append(html_row)

    table_html = f"""
    <table class="results-table">
        <thead>
            <tr>
                {''.join(f'<th>{header}</th>' for header in table_headers)}
            </tr>
        </thead>
        <tbody>
            {''.join(table_rows)}
        </tbody>
    </table>
    """

    # Generate detailed metrics sections
    detailed_metrics_html = ""
    for model_name, result in results.items():
        detailed_metrics_html += _generate_model_detailed_metrics(model_name, result)

    # Generate best models section
    best_models_html = _generate_best_models_section(best_accuracy, best_f1, best_pr_auc,
                                                     best_center_error, best_angle_error, best_iou)

    # Generate image collage section
    image_collage_html = _generate_image_collage_section(results)

    # Generate comprehensive HTML
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Comprehensive Ellipse Detection Model Evaluation Report</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                line-height: 1.6;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
            }}
            .container {{
                max-width: 1400px;
                margin: 0 auto;
                background-color: white;
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            }}
            .header {{
                text-align: center;
                margin-bottom: 40px;
                padding-bottom: 20px;
                border-bottom: 3px solid #007bff;
                background: linear-gradient(135deg, #007bff, #0056b3);
                color: white;
                margin: -30px -30px 40px -30px;
                padding: 30px;
                border-radius: 15px 15px 0 0;
            }}
            .header h1 {{
                margin: 0 0 10px 0;
                font-size: 2.8em;
                font-weight: 300;
            }}
            .header p {{
                margin: 0;
                font-size: 1.2em;
                opacity: 0.9;
            }}
            .comprehensive-badge {{
                display: inline-block;
                background: linear-gradient(45deg, #28a745, #20c997);
                color: white;
                padding: 8px 16px;
                border-radius: 20px;
                font-size: 0.9em;
                font-weight: bold;
                margin-top: 10px;
                box-shadow: 0 4px 8px rgba(40, 167, 69, 0.3);
            }}
            .summary {{
                background: linear-gradient(135deg, #f8f9fa, #e9ecef);
                padding: 25px;
                border-radius: 12px;
                margin-bottom: 30px;
                border-left: 5px solid #007bff;
            }}
            .summary h2 {{
                color: #007bff;
                margin-top: 0;
                font-size: 1.8em;
            }}
            .results-table {{
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                background: white;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }}
            .results-table th {{
                background: linear-gradient(135deg, #007bff, #0056b3);
                color: white;
                padding: 15px 12px;
                text-align: left;
                font-weight: 600;
                font-size: 0.95em;
            }}
            .results-table td {{
                padding: 12px;
                border-bottom: 1px solid #dee2e6;
                font-size: 0.9em;
            }}
            .results-table tr:hover {{
                background-color: #f8f9fa;
            }}
            .best-value {{
                background: linear-gradient(45deg, #28a745, #20c997);
                color: white;
                padding: 4px 8px;
                border-radius: 6px;
                font-weight: bold;
                box-shadow: 0 2px 4px rgba(40, 167, 69, 0.3);
            }}
            .metrics-section {{
                margin: 30px 0;
                padding: 25px;
                background: white;
                border-radius: 12px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                border-left: 5px solid #17a2b8;
            }}
            .metrics-section h3 {{
                color: #17a2b8;
                margin-top: 0;
                font-size: 1.5em;
                display: flex;
                align-items: center;
            }}
            .metrics-section h3::before {{
                content: "📊";
                margin-right: 10px;
                font-size: 1.2em;
            }}
            .metric-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin-top: 20px;
            }}
            .metric-card {{
                background: linear-gradient(135deg, #f8f9fa, #e9ecef);
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid #17a2b8;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .metric-card h4 {{
                margin: 0 0 8px 0;
                color: #495057;
                font-size: 0.9em;
                font-weight: 600;
            }}
            .metric-card .value {{
                font-size: 1.3em;
                font-weight: bold;
                color: #007bff;
            }}
            .classification-section {{
                border-left-color: #28a745;
            }}
            .classification-section h3 {{
                color: #28a745;
            }}
            .classification-section h3::before {{
                content: "🎯";
            }}
            .regression-section {{
                border-left-color: #fd7e14;
            }}
            .regression-section h3 {{
                color: #fd7e14;
            }}
            .regression-section h3::before {{
                content: "📐";
            }}
            .shape-section {{
                border-left-color: #6f42c1;
            }}
            .shape-section h3 {{
                color: #6f42c1;
            }}
            .shape-section h3::before {{
                content: "🔲";
            }}
            .contour-section {{
                border-left-color: #dc3545;
            }}
            .contour-section h3 {{
                color: #dc3545;
            }}
            .contour-section h3::before {{
                content: "📏";
            }}
            .best-models {{
                background: linear-gradient(135deg, #fff3cd, #ffeaa7);
                padding: 25px;
                border-radius: 12px;
                margin: 30px 0;
                border-left: 5px solid #ffc107;
            }}
            .best-models h2 {{
                color: #856404;
                margin-top: 0;
                font-size: 1.8em;
                display: flex;
                align-items: center;
            }}
            .best-models h2::before {{
                content: "🏆";
                margin-right: 10px;
                font-size: 1.2em;
            }}
            .best-model-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 15px;
                margin-top: 20px;
            }}
            .best-model-card {{
                background: white;
                padding: 15px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                border-left: 4px solid #ffc107;
            }}
            .best-model-card h4 {{
                margin: 0 0 8px 0;
                color: #856404;
                font-size: 0.9em;
            }}
            .best-model-card .model-name {{
                font-size: 1.1em;
                font-weight: bold;
                color: #007bff;
            }}
            .best-model-card .metric-value {{
                font-size: 1.2em;
                font-weight: bold;
                color: #28a745;
            }}
            .dataset-info {{
                background: linear-gradient(135deg, #d1ecf1, #bee5eb);
                padding: 20px;
                border-radius: 8px;
                margin: 20px 0;
                border-left: 4px solid #17a2b8;
            }}
            .dataset-info h3 {{
                color: #0c5460;
                margin-top: 0;
            }}
            .footer {{
                text-align: center;
                margin-top: 40px;
                padding-top: 20px;
                border-top: 2px solid #dee2e6;
                color: #6c757d;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Comprehensive Ellipse Detection Evaluation</h1>
                <p>Advanced metrics analysis with shape overlap and contour geometry</p>
                <div class="comprehensive-badge">COMPREHENSIVE METRICS</div>
            </div>
            
            <div class="summary">
                <h2>📊 Evaluation Summary</h2>
                {table_html}
            </div>
            
            {best_models_html}
            
            {image_collage_html}
            
            <div class="dataset-info">
                <h3>📈 Dataset Information</h3>
                <p><strong>Total Samples:</strong> {dataset_info.get('total_samples', 0)}</p>
                <p><strong>Ellipse Samples:</strong> {dataset_info.get('ellipse_count', 0)}</p>
                <p><strong>Line Samples:</strong> {dataset_info.get('line_count', 0)}</p>
            </div>
            
            {detailed_metrics_html}
            
            <div class="footer">
                <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Comprehensive Evaluation Report</p>
            </div>
        </div>
    </body>
    </html>
    """

    # Write HTML file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"📄 Comprehensive HTML report generated: {output_path}")


def _generate_model_detailed_metrics(model_name: str, result: Dict) -> str:
    """Generate detailed metrics section for a single model."""

    html = f"""
    <div class="metrics-section">
        <h3>{model_name}</h3>
    """

    # Classification metrics
    if 'classification' in result:
        cls = result['classification']
        html += f"""
        <div class="classification-section">
            <h3>🎯 Classification Metrics</h3>
            <div class="metric-grid">
                <div class="metric-card">
                    <h4>Accuracy</h4>
                    <div class="value">{cls['accuracy'] * 100:.1f}%</div>
                </div>
                <div class="metric-card">
                    <h4>Balanced Accuracy</h4>
                    <div class="value">{cls['balanced_accuracy'] * 100:.1f}%</div>
                </div>
                <div class="metric-card">
                    <h4>Precision (Macro)</h4>
                    <div class="value">{cls['precision_macro']:.3f}</div>
                </div>
                <div class="metric-card">
                    <h4>Recall (Macro)</h4>
                    <div class="value">{cls['recall_macro']:.3f}</div>
                </div>
                <div class="metric-card">
                    <h4>F1 Score (Macro)</h4>
                    <div class="value">{cls['f1_macro']:.3f}</div>
                </div>
                <div class="metric-card">
                    <h4>PR-AUC</h4>
                    <div class="value">{cls['pr_auc']:.3f}</div>
                </div>
            </div>
        </div>
        """

    # Regression metrics
    if 'regression' in result and result['regression']['center_mae_px'] > 0:
        reg = result['regression']
        html += f"""
        <div class="regression-section">
            <h3>📐 Regression Metrics (Ellipse Samples Only)</h3>
            <div class="metric-grid">
                <div class="metric-card">
                    <h4>Center MAE (px)</h4>
                    <div class="value">{reg['center_mae_px']:.1f}</div>
                </div>
                <div class="metric-card">
                    <h4>Normalized Center MAE</h4>
                    <div class="value">{reg['normalized_center_mae']:.3f}</div>
                </div>
                <div class="metric-card">
                    <h4>Angle MAE (deg)</h4>
                    <div class="value">{reg['angle_mae_deg']:.1f}°</div>
                </div>
                <div class="metric-card">
                    <h4>Axis A Error (%)</h4>
                    <div class="value">{reg['axes_a_rel_error_pct']:.1f}%</div>
                </div>
                <div class="metric-card">
                    <h4>Axis B Error (%)</h4>
                    <div class="value">{reg['axes_b_rel_error_pct']:.1f}%</div>
                </div>
                <div class="metric-card">
                    <h4>Mean Axis Error (%)</h4>
                    <div class="value">{reg['axes_rel_error_mean_pct']:.1f}%</div>
                </div>
            </div>
        </div>
        """

        # Shape overlap metrics
    if 'shape_overlap' in result and result['shape_overlap']['mask_iou_mean'] > 0:
        shape = result['shape_overlap']
        html += f"""
        <div class="shape-section">
            <h3>🔲 Shape Overlap Metrics</h3>
            <div class="metric-grid">
                <div class="metric-card">
                    <h4>Mask IoU</h4>
                    <div class="value">{shape['mask_iou_mean']:.3f} ± {shape['mask_iou_std']:.3f}</div>
                </div>
                <div class="metric-card">
                    <h4>Mask Dice</h4>
                    <div class="value">{shape['mask_dice_mean']:.3f} ± {shape['mask_dice_std']:.3f}</div>
                </div>
            </div>
        </div>
        """

    # Contour geometry metrics
    if 'contour_geometry' in result and result['contour_geometry']['chamfer_distance_mean'] > 0:
        contour = result['contour_geometry']
        html += f"""
        <div class="contour-section">
            <h3>📏 Contour Geometry Metrics</h3>
            <div class="metric-grid">
                <div class="metric-card">
                    <h4>Chamfer Distance</h4>
                    <div class="value">{contour['chamfer_distance_mean']:.2f} ± {contour['chamfer_distance_std']:.2f}</div>
                </div>
            </div>
        </div>
        """

    html += "</div>"
    return html


def _generate_best_models_section(best_accuracy, best_f1, best_pr_auc, best_center_error, best_angle_error,
                                  best_iou) -> str:
    """Generate best models section."""

    html = """
    <div class="best-models">
        <h2>🏆 Best Performing Models</h2>
        <div class="best-model-grid">
    """

    # Classification best models
    html += f"""
            <div class="best-model-card">
                <h4>Best Accuracy</h4>
                <div class="model-name">{best_accuracy[0]}</div>
                <div class="metric-value">{best_accuracy[1]['classification']['accuracy'] * 100:.1f}%</div>
            </div>
            <div class="best-model-card">
                <h4>Best F1 Score</h4>
                <div class="model-name">{best_f1[0]}</div>
                <div class="metric-value">{best_f1[1]['classification']['f1_macro']:.3f}</div>
            </div>
            <div class="best-model-card">
                <h4>Best PR-AUC</h4>
                <div class="model-name">{best_pr_auc[0]}</div>
                <div class="metric-value">{best_pr_auc[1]['classification']['pr_auc']:.3f}</div>
            </div>
    """

    # Regression best models
    if best_center_error:
        html += f"""
            <div class="best-model-card">
                <h4>Best Center Error</h4>
                <div class="model-name">{best_center_error[0]}</div>
                <div class="metric-value">{best_center_error[1]['regression']['center_mae_px']:.1f} px</div>
            </div>
        """

    if best_angle_error:
        html += f"""
            <div class="best-model-card">
                <h4>Best Angle Error</h4>
                <div class="model-name">{best_angle_error[0]}</div>
                <div class="metric-value">{best_angle_error[1]['regression']['angle_mae_deg']:.1f}°</div>
            </div>
        """

    # Shape overlap best model
    if best_iou:
        html += f"""
            <div class="best-model-card">
                <h4>Best Shape IoU</h4>
                <div class="model-name">{best_iou[0]}</div>
                <div class="metric-value">{best_iou[1]['shape_overlap']['mask_iou_mean']:.3f}</div>
            </div>
        """

    html += """
        </div>
    </div>
    """

    return html


def _generate_lightning_html_report(results: Dict[str, Dict], output_path: str, dataset_info: Dict):
    """Generate HTML report for Lightning metrics (legacy)."""

    # Create summary table data
    summary_data = []
    for model_name, result in results.items():
        row = {
            'Model': model_name,
            'Accuracy': f"{result['classification']['accuracy']:.3f}",
            'Precision': f"{result['classification']['precision_macro']:.3f}",
            'Recall': f"{result['classification']['recall_macro']:.3f}",
            'F1-Score': f"{result['classification']['f1_macro']:.3f}",
            'PR-AUC': f"{result['classification']['pr_auc']:.3f}"
        }

        if result['regression']:
            row.update({
                'Center Error (px)': f"{result['regression']['center_mae_px']:.2f}",
                'Angle Error (°)': f"{result['regression']['angle_mae_deg']:.1f}",
                'Axis A Error (%)': f"{result['regression']['axes_a_rel_error_pct']:.1f}",
                'Axis B Error (%)': f"{result['regression']['axes_b_rel_error_pct']:.1f}"
            })
        else:
            row.update({
                'Center Error (px)': 'N/A',
                'Angle Error (°)': 'N/A',
                'Axis A Error (%)': 'N/A',
                'Axis B Error (%)': 'N/A'
            })

        summary_data.append(row)

    # Find best models
    best_accuracy = max(results.items(), key=lambda x: x[1]['classification']['accuracy'])
    best_f1 = max(results.items(), key=lambda x: x[1]['classification']['f1_macro'])

    best_center_error = None
    best_angle_error = None
    if any(r['regression'] for r in results.values()):
        best_center_error = min(results.items(), key=lambda x: x[1]['regression']['center_mae_px'])
        best_angle_error = min(results.items(), key=lambda x: x[1]['regression']['angle_mae_deg'])

    # Generate HTML content
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Ellipse Detection Model Evaluation Report</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                line-height: 1.6;
                margin: 0;
                padding: 20px;
                background-color: #f5f5f5;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background-color: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 0 20px rgba(0,0,0,0.1);
            }}
            .header {{
                text-align: center;
                margin-bottom: 40px;
                padding-bottom: 20px;
                border-bottom: 3px solid #007bff;
            }}
            .header h1 {{
                color: #007bff;
                margin-bottom: 10px;
                font-size: 2.5em;
            }}
            .header p {{
                color: #666;
                font-size: 1.1em;
            }}
            .summary {{
                background-color: #f8f9fa;
                padding: 20px;
                border-radius: 8px;
                margin-bottom: 30px;
            }}
            .summary h2 {{
                color: #007bff;
                margin-top: 0;
            }}
            .summary-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }}
            .summary-card {{
                background-color: white;
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid #007bff;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .summary-card h3 {{
                margin: 0 0 10px 0;
                color: #333;
                font-size: 1.1em;
            }}
            .summary-card p {{
                margin: 0;
                color: #666;
                font-size: 0.9em;
            }}
            .best-model {{
                color: #28a745;
                font-weight: bold;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                background-color: white;
                border-radius: 8px;
                overflow: hidden;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            th, td {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }}
            th {{
                background-color: #007bff;
                color: white;
                font-weight: bold;
            }}
            tr:hover {{
                background-color: #f5f5f5;
            }}
            .metric-section {{
                margin: 30px 0;
            }}
            .metric-section h2 {{
                color: #007bff;
                border-bottom: 2px solid #007bff;
                padding-bottom: 10px;
            }}
            .model-details {{
                background-color: #f8f9fa;
                padding: 20px;
                border-radius: 8px;
                margin: 20px 0;
            }}
            .model-details h3 {{
                color: #007bff;
                margin-top: 0;
            }}
            .metrics-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 15px;
                margin-top: 15px;
            }}
            .metric-item {{
                background-color: white;
                padding: 10px;
                border-radius: 5px;
                text-align: center;
                border: 1px solid #ddd;
            }}
            .metric-value {{
                font-size: 1.2em;
                font-weight: bold;
                color: #007bff;
            }}
            .metric-label {{
                font-size: 0.9em;
                color: #666;
                margin-top: 5px;
            }}
            .footer {{
                text-align: center;
                margin-top: 40px;
                padding-top: 20px;
                border-top: 1px solid #ddd;
                color: #666;
            }}
            .lightning-badge {{
                display: inline-block;
                background-color: #792ee5;
                color: white;
                padding: 5px 10px;
                border-radius: 15px;
                font-size: 0.8em;
                font-weight: bold;
                margin-left: 10px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🎯 Ellipse Detection Model Evaluation Report</h1>
                <p>Comprehensive performance analysis using PyTorch Lightning <span class="lightning-badge">⚡</span></p>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <div class="summary">
                <h2>📊 Executive Summary</h2>
                <div class="summary-grid">
                    <div class="summary-card">
                        <h3>📈 Best Accuracy</h3>
                        <p><span class="best-model">{best_accuracy[0]}</span><br>
                        {best_accuracy[1]['classification']['accuracy']:.3f}</p>
                    </div>
                    <div class="summary-card">
                        <h3>🎯 Best F1-Score</h3>
                        <p><span class="best-model">{best_f1[0]}</span><br>
                        {best_f1[1]['classification']['f1_macro']:.3f}</p>
            </div>
    """

    if best_center_error:
        html_content += f"""
                    <div class="summary-card">
                        <h3>📍 Best Center Error</h3>
                        <p><span class="best-model">{best_center_error[0]}</span><br>
                        {best_center_error[1]['regression']['center_mae_px']:.2f}px</p>
                    </div>
                    <div class="summary-card">
                        <h3>🔄 Best Angle Error</h3>
                        <p><span class="best-model">{best_angle_error[0]}</span><br>
                        {best_angle_error[1]['regression']['angle_mae_deg']:.1f}°</p>
                    </div>
        """

    html_content += f"""
                </div>
            </div>
            
            <div class="metric-section">
                <h2>📋 Performance Summary Table</h2>
                <table>
                    <thead>
                    <tr>
                        <th>Model</th>
                        <th>Accuracy</th>
                        <th>Precision</th>
                        <th>Recall</th>
                            <th>F1-Score</th>
                        <th>PR-AUC</th>
    """

    if any(r['regression'] for r in results.values()):
        html_content += """
                                <th>Center Error (px)</th>
                                <th>Angle Error (°)</th>
                                <th>Axis A Error (%)</th>
                                <th>Axis B Error (%)</th>
            """

    html_content += """
                    </tr>
                    </thead>
                    <tbody>
    """

    for row in summary_data:
        html_content += f"""
                    <tr>
                            <td><strong>{row['Model']}</strong></td>
                            <td>{row['Accuracy']}</td>
                            <td>{row['Precision']}</td>
                            <td>{row['Recall']}</td>
                            <td>{row['F1-Score']}</td>
                            <td>{row['PR-AUC']}</td>
        """

        if any(r['regression'] for r in results.values()):
            html_content += f"""
                            <td>{row['Center Error (px)']}</td>
                            <td>{row['Angle Error (°)']}</td>
                            <td>{row['Axis A Error (%)']}</td>
                            <td>{row['Axis B Error (%)']}</td>
            """

        html_content += """
                    </tr>
        """

    html_content += """
                    </tbody>
                </table>
            </div>
    """

    # Add detailed model sections
    for model_name, result in results.items():
        html_content += f"""
            <div class="model-details">
                <h3>🤖 {model_name}</h3>
                <div class="metrics-grid">
                    <div class="metric-item">
                        <div class="metric-value">{result['classification']['accuracy']:.3f}</div>
                        <div class="metric-label">Accuracy</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['classification']['precision_macro']:.3f}</div>
                        <div class="metric-label">Precision</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['classification']['recall_macro']:.3f}</div>
                        <div class="metric-label">Recall</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['classification']['f1_macro']:.3f}</div>
                        <div class="metric-label">F1-Score</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['classification']['pr_auc']:.3f}</div>
                        <div class="metric-label">PR-AUC</div>
                    </div>
        """

        if result['regression']:
            html_content += f"""
                    <div class="metric-item">
                        <div class="metric-value">{result['regression']['center_mae_px']:.2f}px</div>
                        <div class="metric-label">Center Error</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['regression']['angle_mae_deg']:.1f}°</div>
                        <div class="metric-label">Angle Error</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['regression']['axes_a_rel_error_pct']:.1f}%</div>
                        <div class="metric-label">Axis A Error</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">{result['regression']['axes_b_rel_error_pct']:.1f}%</div>
                        <div class="metric-label">Axis B Error</div>
                    </div>
            """

        html_content += f"""
                </div>
                <p><strong>Dataset Info:</strong> {result['num_samples']:,} total samples, {result['num_ellipses']:,} ellipses</p>
        """

        # Add Lightning-specific metrics if available
        if 'lightning_metrics' in result:
            html_content += """
                <details style="margin-top: 15px;">
                    <summary style="cursor: pointer; font-weight: bold; color: #007bff;">⚡ Lightning Metrics</summary>
                    <div style="margin-top: 10px; background-color: #f8f9fa; padding: 10px; border-radius: 5px;">
            """
            for key, value in result['lightning_metrics'].items():
                if key.startswith('val/'):
                    html_content += f"<p><strong>{key}:</strong> {value:.3f}</p>"
            html_content += """
            </div>
                </details>
            """

    html_content += """
            </div>
    """

    # Add dataset info if provided
    if dataset_info:
        html_content += f"""
            <div class="metric-section">
                <h2>📊 Dataset Information</h2>
                <div class="summary-grid">
                    <div class="summary-card">
                        <h3>Total Samples</h3>
                        <p>{dataset_info.get('total_samples', 'N/A'):,}</p>
                </div>
                    <div class="summary-card">
                        <h3>Ellipses</h3>
                        <p>{dataset_info.get('ellipse_count', 'N/A'):,}</p>
                    </div>
                    <div class="summary-card">
                        <h3>Lines</h3>
                        <p>{dataset_info.get('line_count', 'N/A'):,}</p>
                    </div>
                </div>
            </div>
        """

    html_content += f"""
            <div class="footer">
                <p>Report generated by Ellipse Detection Model Evaluator</p>
                <p>Powered by PyTorch Lightning <span class="lightning-badge">⚡</span></p>
            </div>
        </div>
    </body>
    </html>
    """

    # Write HTML file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"📄 HTML report generated: {output_path}")


def main():
    """Main function for command-line evaluation."""
    parser = argparse.ArgumentParser(description='Comprehensive model evaluation with HTML report generation')
    parser.add_argument('--models', nargs='+', required=True,
                        help='Model checkpoint paths (format: path:description)')
    parser.add_argument('--manifest', required=True, help='Path to validation manifest')
    parser.add_argument('--img-root', default=None, help='Image root directory')
    parser.add_argument('--output', default='model_comparison_report.html',
                        help='Output HTML report path')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for evaluation')
    parser.add_argument('--img-size', type=int, default=224, help='Input image size')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--device', default=None, help='Device to use (cuda/cpu)')
    parser.add_argument('--comprehensive', action='store_true', default=True,
                        help='Use comprehensive metrics (default)')
    parser.add_argument('--lightning-only', action='store_true',
                        help='Use only Lightning\'s built-in metrics')
    parser.add_argument('--no-shape-metrics', action='store_true',
                        help='Skip expensive shape overlap metrics')
    
    # Filter configuration arguments
    parser.add_argument('--use-gradient-cleaning', action='store_true',
                        help='Apply gradient-based background cleaning to highlight edges')
    parser.add_argument('--gradient-cleaning-method', 
                        choices=['sobel', 'laplacian', 'canny', 'bilateral', 'gaussian', 'adaptive', 'otsu'], 
                        default='sobel', help='Method for gradient cleaning')
    parser.add_argument('--exclude-circles', action='store_true',
                        help='Filter out near-circular ellipses')
    parser.add_argument('--circle-threshold', type=float, default=0.9,
                        help='Circularity threshold (min(a,b)/max(a,b) >= threshold = circle)')
    parser.add_argument('--no-auto-detect-filters', dest='auto_detect_filters', action='store_false',
                        help='Disable automatic filter detection from model checkpoints')

    args = parser.parse_args()

    # Determine evaluation type
    use_comprehensive = args.comprehensive and not args.lightning_only
    eval_type = "comprehensive" if use_comprehensive else "lightning"

    print(f"⚡ Starting {eval_type} model evaluation...")
    print(f"📊 Evaluating {len(args.models)} models")
    print(f"📄 Output report: {args.output}")

    # Initialize Lightning evaluator
    evaluator = LightningEllipseEvaluator(
        manifest_path=args.manifest,
        img_root=args.img_root,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        device=args.device,
        compute_shape_metrics=not args.no_shape_metrics,
        # Filter configuration
        use_gradient_cleaning=args.use_gradient_cleaning,
        gradient_cleaning_method=args.gradient_cleaning_method,
        exclude_circles=args.exclude_circles,
        circle_threshold=args.circle_threshold,
        auto_detect_filters=args.auto_detect_filters
    )

    # Get dataset info
    dataset_info = {
        'total_samples': len(evaluator.dataset),
        'ellipse_count': sum(1 for _, label, _, _ in evaluator.dataset if label == 1),
        'line_count': sum(1 for _, label, _, _ in evaluator.dataset if label == 0)
    }

    # Load and evaluate models
    results = {}
    for i, model_spec in enumerate(args.models, 1):
        if ':' in model_spec:
            parts = model_spec.split(':')
            model_path = parts[0]
            model_name = ':'.join(parts[1:])  # Join all parts after the first colon
        else:
            model_path = model_spec
            model_name = f"Model_{i}"

        print(f"📦 Loading model {i}/{len(args.models)}: {model_name}")
        try:
            evaluator.load_model(model_path, model_name)
            print(f"🚀 Running {eval_type} evaluation for {model_name}...")
            results[model_name] = evaluator.evaluate_model(model_name, use_comprehensive_metrics=use_comprehensive,
                                                           collect_samples=True)
            print(f"✅ {model_name} completed!")
        except Exception as e:
            print(f"❌ Error evaluating {model_name}: {str(e)}")
            continue

    if not results:
        print("❌ No models were successfully evaluated!")
        return

    # Generate HTML report
    print(f"📄 Generating HTML report...")
    generate_html_report(results, args.output, dataset_info)

    # Print summary
    print(f"\n🎉 Evaluation completed successfully!")
    print(f"📊 Evaluated {len(results)} models")
    print(f"📄 HTML report saved to: {args.output}")

    # Show best models
    best_accuracy = max(results.items(), key=lambda x: x[1]['classification']['accuracy'])
    best_f1 = max(results.items(), key=lambda x: x[1]['classification']['f1_macro'])

    print(f"\n🏆 Best Models:")
    print(f"  📈 Best Accuracy: {best_accuracy[0]} ({best_accuracy[1]['classification']['accuracy']:.3f})")
    print(f"  🎯 Best F1-Score: {best_f1[0]} ({best_f1[1]['classification']['f1_macro']:.3f})")


def _generate_image_collage_section(results: Dict[str, Dict]) -> str:
    """Generate image collage section for best/worst samples."""

    html = """
    <div class="image-collage">
        <h2>🖼️ Best & Worst Sample Visualizations</h2>
        <p>Visualization of the best and worst performing samples based on Dice score.</p>
        
        <div class="collage-container">
    """

    # Generate collages for each model
    for model_name, result in results.items():
        if 'samples' not in result:
            continue

        samples = result['samples']
        best_samples = samples.get('best_samples', [])
        worst_samples = samples.get('worst_samples', [])

        if not best_samples and not worst_samples:
            continue

        html += f"""
            <div class="model-collage">
                <h3>📊 Model: {model_name}</h3>
                <p>Total samples: {samples.get('total_samples', 0)} | Best: {len(best_samples)} | Worst: {len(worst_samples)}</p>
                
                <div class="samples-grid">
                    <div class="best-samples">
                        <h4>🏆 Best 5% Samples (Highest Dice Scores)</h4>
                        <div class="image-grid">
        """

        # Generate best samples
        for i, sample in enumerate(best_samples[:8]):  # Limit to 8 samples
            try:
                # Create image collage
                img_data = _create_sample_visualization(sample, f"{model_name}_best_{i}")
                html += f"""
                            <div class="sample-item">
                                <img src="data:image/png;base64,{img_data}" alt="Best sample {i}" />
                                <p class="dice-score">Dice: {sample['dice_score']:.3f}</p>
                            </div>
                """
            except Exception as e:
                html += f"""
                            <div class="sample-item error">
                                <p>Error generating image: {str(e)}</p>
                            </div>
                """

        html += """
                        </div>
                    </div>
                    
                    <div class="worst-samples">
                        <h4>⚠️ Worst 5% Samples (Lowest Dice Scores)</h4>
                        <div class="image-grid">
        """

        # Generate worst samples
        for i, sample in enumerate(worst_samples[:8]):  # Limit to 8 samples
            try:
                # Create image collage
                img_data = _create_sample_visualization(sample, f"{model_name}_worst_{i}")
                html += f"""
                            <div class="sample-item">
                                <img src="data:image/png;base64,{img_data}" alt="Worst sample {i}" />
                                <p class="dice-score">Dice: {sample['dice_score']:.3f}</p>
                            </div>
                """
            except Exception as e:
                html += f"""
                            <div class="sample-item error">
                                <p>Error generating image: {str(e)}</p>
                            </div>
                """

        html += """
                        </div>
                    </div>
                </div>
            </div>
        """

    html += """
        </div>
    </div>
    
    <style>
    .image-collage {
        margin: 30px 0;
        padding: 20px;
        background: #f8f9fa;
        border-radius: 10px;
        border: 1px solid #e9ecef;
    }
    
    .collage-container {
        display: flex;
        flex-direction: column;
        gap: 30px;
    }
    
    .model-collage {
        background: white;
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin-bottom: 20px;
    }
    
    .model-collage h3 {
        color: #495057;
        margin-bottom: 10px;
        padding-bottom: 10px;
        border-bottom: 2px solid #dee2e6;
    }
    
    .samples-grid {
        display: flex;
        flex-direction: column;
        gap: 25px;
    }
    
    .best-samples, .worst-samples {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #e9ecef;
    }
    
    .best-samples h4, .worst-samples h4 {
        color: #495057;
        margin-bottom: 15px;
        font-size: 1.1em;
    }
    
    .image-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
        gap: 15px;
        padding: 10px;
    }
    
    .sample-item {
        background: white;
        padding: 10px;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        text-align: center;
    }
    
    .sample-item img {
        max-width: 100%;
        height: auto;
        border-radius: 4px;
        border: 1px solid #dee2e6;
    }
    
    .dice-score {
        margin: 8px 0 0 0;
        font-weight: bold;
        color: #495057;
        font-size: 0.9em;
    }
    
    .sample-item.error {
        background: #f8d7da;
        border-color: #f5c6cb;
        color: #721c24;
    }
    
    .placeholder {
        padding: 40px 20px;
        text-align: center;
        background: #f8f9fa;
        border: 2px dashed #dee2e6;
        border-radius: 8px;
        color: #6c757d;
    }
    
    .placeholder ul {
        text-align: left;
        display: inline-block;
        margin-top: 15px;
    }
    </style>
    """

    return html


def _create_sample_visualization(sample, sample_id):
    """Create a visualization showing original image and ellipse canvas side by side."""
    import cv2
    import numpy as np
    import base64
    from io import BytesIO
    from PIL import Image
    import torch
    import math

    try:
        # Get sample data
        img_tensor = sample['img']  # (C, H, W) in [0, 1]
        pred_reg = sample['pred']  # (6,)
        tgt_reg = sample['tgt']  # (6,)
        img_wh = sample['wh']  # (2,)

        # Convert tensor to numpy
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pred_reg = pred_reg.numpy()
        tgt_reg = tgt_reg.numpy()
        img_wh = img_wh.numpy()

        # Create ellipse canvas
        canvas = _draw_ellipses_on_blank_canvas(pred_reg, tgt_reg, img_wh)

        # Resize images to same height
        target_height = 150
        img_resized = cv2.resize(img_np, (target_height, target_height))
        canvas_resized = cv2.resize(canvas, (target_height, target_height))

        # Concatenate horizontally
        combined = np.concatenate([img_resized, canvas_resized], axis=1)

        # Add labels
        cv2.putText(combined, "Original", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, "Ellipses", (target_height + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Convert to base64
        pil_img = Image.fromarray(combined)
        buffer = BytesIO()
        pil_img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()

        return img_str

    except Exception as e:
        # Return a placeholder image if generation fails
        placeholder = np.zeros((150, 300, 3), dtype=np.uint8)
        cv2.putText(placeholder, f"Error: {str(e)[:20]}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        pil_img = Image.fromarray(placeholder)
        buffer = BytesIO()
        pil_img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return img_str


def _draw_ellipses_on_blank_canvas(pred_reg, tgt_reg, img_wh, canvas_size=150):
    """Draw ellipses on blank canvas with proper scaling."""
    import cv2
    import numpy as np
    import math

    W, H = int(img_wh[0]), int(img_wh[1])

    def denorm_xy(xn, yn):
        # Convert from [0,1] normalized coordinates back to pixel coordinates
        cx = float(xn * W)
        cy = float(yn * H)
        return cx, cy

    def axes_pix(la, lb):
        # Convert from log-space back to pixel values
        a_norm = float(np.exp(la))  # a/W
        b_norm = float(np.exp(lb))  # b/H
        a_pix = a_norm * W  # Convert to actual pixels
        b_pix = b_norm * H  # Convert to actual pixels
        return a_pix, b_pix

    def deg_from_sc(s, c):
        # Model outputs sin(2θ) and cos(2θ), so we need to divide by 2
        angle_rad = math.atan2(s, c) / 2.0
        return float(angle_rad * (180.0 / math.pi))

    # pred
    pcx, pcy = denorm_xy(pred_reg[0], pred_reg[1])
    pa, pb = axes_pix(pred_reg[2], pred_reg[3])
    pang = deg_from_sc(pred_reg[4], pred_reg[5])
    # gt
    gcx, gcy = denorm_xy(tgt_reg[0], tgt_reg[1])
    ga, gb = axes_pix(tgt_reg[2], tgt_reg[3])
    gang = deg_from_sc(tgt_reg[4], tgt_reg[5])

    # Create blank canvas
    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)

    # Scale coordinates to canvas size
    scale_x = canvas_size / W
    scale_y = canvas_size / H

    # Scale ellipse parameters
    pcx_scaled = pcx * scale_x
    pcy_scaled = pcy * scale_y
    pa_scaled = pa * scale_x
    pb_scaled = pb * scale_y

    gcx_scaled = gcx * scale_x
    gcy_scaled = gcy * scale_y
    ga_scaled = ga * scale_x
    gb_scaled = gb * scale_y

    # Draw both ellipses on the same canvas
    cv2.ellipse(canvas, (int(gcx_scaled), int(gcy_scaled)), (int(ga_scaled), int(gb_scaled)), gang, 0, 360,
                (0, 255, 0), 2, cv2.LINE_AA)  # Green for ground truth
    cv2.ellipse(canvas, (int(pcx_scaled), int(pcy_scaled)), (int(pa_scaled), int(pb_scaled)), pang, 0, 360,
                (255, 0, 0), 2, cv2.LINE_AA)  # Red for prediction

    return canvas


if __name__ == "__main__":
    main()
