#!/usr/bin/env python3
"""
Interactive Dash app for ellipse detection model evaluation and comparison.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import math
import cv2
from collections import defaultdict
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State, callback_context, dash_table
import dash_bootstrap_components as dbc
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    precision_recall_curve, auc, balanced_accuracy_score
)
import warnings
warnings.filterwarnings('ignore')

# Import your model classes
from ellipse_classifier.model import EllipseNet
from ellipse_classifier.data import EllipseDataset
from ellipse_classifier.transforms import make_eval_transforms
from torch.utils.data import DataLoader


class EllipseEvaluator:
    """Comprehensive evaluator for ellipse detection models."""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
    def load_model(self, model_path: str, model_class=EllipseNet) -> torch.nn.Module:
        """Load a trained model."""
        model = model_class()
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            # Remove 'net.' prefix if present (from Lightning)
            state_dict = {k.replace('net.', ''): v for k, v in state_dict.items()}
        else:
            state_dict = checkpoint
            
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model
    
    def create_ellipse_mask(self, center: Tuple[float, float], axes: Tuple[float, float], 
                          angle: float, img_size: Tuple[int, int]) -> np.ndarray:
        """Create a binary mask for an ellipse."""
        mask = np.zeros(img_size, dtype=np.uint8)
        center_int = (int(center[0]), int(center[1]))
        axes_int = (int(axes[0]), int(axes[1]))
        cv2.ellipse(mask, center_int, axes_int, angle, 0, 360, 255, -1)
        return mask
    
    def compute_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute IoU between two binary masks."""
        # Convert to binary (0/1) if masks contain values like 255
        mask1_binary = (mask1 > 0).astype(np.uint8)
        mask2_binary = (mask2 > 0).astype(np.uint8)
        
        intersection = np.logical_and(mask1_binary, mask2_binary).sum()
        union = np.logical_or(mask1_binary, mask2_binary).sum()
        return intersection / union if union > 0 else 0.0
    
    def compute_dice(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute Dice coefficient between two binary masks."""
        # Convert to binary (0/1) if masks contain values like 255
        mask1_binary = (mask1 > 0).astype(np.uint8)
        mask2_binary = (mask2 > 0).astype(np.uint8)
        
        intersection = np.logical_and(mask1_binary, mask2_binary).sum()
        return 2 * intersection / (mask1_binary.sum() + mask2_binary.sum()) if (mask1_binary.sum() + mask2_binary.sum()) > 0 else 0.0
    
    def sample_ellipse_contour(self, center: Tuple[float, float], axes: Tuple[float, float], 
                             angle: float, num_points: int = 100) -> np.ndarray:
        """Sample points on an ellipse contour."""
        t = np.linspace(0, 2 * np.pi, num_points)
        a, b = axes
        cx, cy = center
        
        # Parametric ellipse equations
        x = a * np.cos(t)
        y = b * np.sin(t)
        
        # Rotate by angle
        cos_a, sin_a = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        x_rot = x * cos_a - y * sin_a
        y_rot = x * sin_a + y * cos_a
        
        # Translate to center
        points = np.column_stack([x_rot + cx, y_rot + cy])
        return points
    
    def chamfer_distance(self, points1: np.ndarray, points2: np.ndarray) -> float:
        """Compute bidirectional Chamfer distance between two point sets."""
        def one_way_chamfer(p1, p2):
            distances = np.sqrt(((p1[:, np.newaxis] - p2[np.newaxis, :]) ** 2).sum(axis=2))
            return np.mean(np.min(distances, axis=1))
        
        return (one_way_chamfer(points1, points2) + one_way_chamfer(points2, points1)) / 2
    
    def evaluate_model(self, model: torch.nn.Module, dataloader: DataLoader, 
                      model_name: str = "Model") -> Dict:
        """Evaluate a single model and return comprehensive metrics."""
        
        all_predictions = []
        all_targets = []
        all_is_ellipse_gt = []
        
        ellipse_metrics = {
            'center_errors': [],
            'center_errors_normalized': [],
            'axis_a_errors': [],
            'axis_b_errors': [],
            'angle_errors': [],
            'angle_errors_elongated': [],  # b/a <= 0.95
            'angle_errors_circular': [],   # 0.95 < b/a <= 0.99
            'iou_scores': [],
            'dice_scores': [],
            'chamfer_distances': []
        }
        
        with torch.no_grad():
            for batch_idx, (images, y_cls, y_reg, metadata) in enumerate(dataloader):
                images = images.to(self.device)
                y_cls = y_cls.to(self.device)
                y_reg = y_reg.to(self.device)
                
                # Get predictions
                logits, reg_pred = model(images)
                
                # Classification predictions
                cls_pred = torch.argmax(logits, dim=1)
                is_ellipse_pred = (cls_pred == 1).cpu().numpy()
                is_ellipse_gt = (y_cls == 1).cpu().numpy()
                
                all_predictions.extend(is_ellipse_pred)
                all_targets.extend(is_ellipse_gt)
                all_is_ellipse_gt.extend(is_ellipse_gt)
                
                # Process ellipse samples only
                ellipse_mask = is_ellipse_gt
                if ellipse_mask.any():
                    ellipse_reg_pred = reg_pred[ellipse_mask]
                    ellipse_reg_gt = y_reg[ellipse_mask]
                    ellipse_images = images[ellipse_mask]
                    
                    # Convert predictions and targets to numpy
                    pred_np = ellipse_reg_pred.cpu().numpy()
                    gt_np = ellipse_reg_gt.cpu().numpy()
                    
                    for i in range(len(pred_np)):
                        # Parse predictions (assuming normalized coordinates)
                        px, py, pla, plb, psin, pcos = pred_np[i]
                        tx, ty, tla, tlb, tsin, tcos = gt_np[i]
                        
                        # Convert from normalized to pixel coordinates
                        img_h, img_w = ellipse_images[i].shape[-2:]
                        
                        # Center coordinates
                        pred_cx, pred_cy = px * img_w, py * img_h
                        gt_cx, gt_cy = tx * img_w, ty * img_h
                        
                        # Axis lengths (convert from log space)
                        pred_a, pred_b = np.exp(pla) * img_w, np.exp(plb) * img_h
                        gt_a, gt_b = np.exp(tla) * img_w, np.exp(tlb) * img_h
                        
                        # Angles (convert from sin/cos)
                        pred_angle = np.degrees(np.arctan2(psin, pcos)) / 2.0
                        gt_angle = np.degrees(np.arctan2(tsin, tcos)) / 2.0
                        
                        # Center error
                        center_error = abs(pred_cx - gt_cx) + abs(pred_cy - gt_cy)
                        ellipse_metrics['center_errors'].append(center_error)
                        
                        # Normalized center error
                        max_axis = max(gt_a, gt_b)
                        normalized_center_error = center_error / max_axis if max_axis > 0 else 0
                        ellipse_metrics['center_errors_normalized'].append(normalized_center_error)
                        
                        # Axis errors (relative)
                        axis_a_error = 100 * abs(pred_a - gt_a) / gt_a if gt_a > 0 else 0
                        axis_b_error = 100 * abs(pred_b - gt_b) / gt_b if gt_b > 0 else 0
                        ellipse_metrics['axis_a_errors'].append(axis_a_error)
                        ellipse_metrics['axis_b_errors'].append(axis_b_error)
                        
                        # Angle error (180° symmetric)
                        angle_diff = abs(pred_angle - gt_angle)
                        angle_error = min(angle_diff, 180 - angle_diff)  # 180° symmetry
                        ellipse_metrics['angle_errors'].append(angle_error)
                        
                        # Categorize by shape
                        aspect_ratio = min(gt_a, gt_b) / max(gt_a, gt_b) if max(gt_a, gt_b) > 0 else 1
                        if aspect_ratio <= 0.95:
                            ellipse_metrics['angle_errors_elongated'].append(angle_error)
                        elif aspect_ratio <= 0.99:
                            ellipse_metrics['angle_errors_circular'].append(angle_error)
                        
                        # Shape overlap metrics
                        try:
                            # Create masks
                            gt_mask = self.create_ellipse_mask((gt_cx, gt_cy), (gt_a/2, gt_b/2), gt_angle, (img_h, img_w))
                            pred_mask = self.create_ellipse_mask((pred_cx, pred_cy), (pred_a/2, pred_b/2), pred_angle, (img_h, img_w))
                            
                            # IoU and Dice
                            iou = self.compute_iou(gt_mask, pred_mask)
                            dice = self.compute_dice(gt_mask, pred_mask)
                            ellipse_metrics['iou_scores'].append(iou)
                            ellipse_metrics['dice_scores'].append(dice)
                            
                            # Chamfer distance
                            gt_contour = self.sample_ellipse_contour((gt_cx, gt_cy), (gt_a/2, gt_b/2), gt_angle)
                            pred_contour = self.sample_ellipse_contour((pred_cx, pred_cy), (pred_a/2, pred_b/2), pred_angle)
                            chamfer_dist = self.chamfer_distance(gt_contour, pred_contour)
                            ellipse_metrics['chamfer_distances'].append(chamfer_dist)
                            
                        except Exception as e:
                            # Skip if mask creation fails
                            pass
        
        # Compute classification metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        balanced_acc = balanced_accuracy_score(all_targets, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_predictions, average='binary')
        
        # PR-AUC
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(all_targets, all_predictions)
            pr_auc = auc(recall_curve, precision_curve)
        except:
            pr_auc = 0.0
        
        # Compute ellipse regression metrics
        ellipse_results = {}
        for key, values in ellipse_metrics.items():
            if values:
                ellipse_results[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'median': np.median(values),
                    'count': len(values)
                }
            else:
                ellipse_results[key] = {'mean': 0, 'std': 0, 'median': 0, 'count': 0}
        
        return {
            'model_name': model_name,
            'classification': {
                'accuracy': accuracy,
                'balanced_accuracy': balanced_acc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'pr_auc': pr_auc
            },
            'ellipse_regression': ellipse_results,
            'total_samples': len(all_targets),
            'ellipse_samples': sum(all_is_ellipse_gt)
        }


# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Ellipse Detection Model Evaluator"

# Global variables
evaluator = None
current_results = []
dataset_info = {}

# App layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("Ellipse Detection Model Evaluator", className="text-center mb-4"),
            html.Hr()
        ])
    ]),
    
    # Configuration Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Configuration"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Validation Manifest:"),
                            dbc.Input(id="manifest-input", type="text", placeholder="path/to/val_manifest.txt"),
                        ], width=6),
                        dbc.Col([
                            dbc.Label("Image Root (optional):"),
                            dbc.Input(id="img-root-input", type="text", placeholder="path/to/images"),
                        ], width=6)
                    ]),
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Batch Size:"),
                            dbc.Input(id="batch-size-input", type="number", value=32, min=1, max=256),
                        ], width=3),
                        dbc.Col([
                            dbc.Label("Image Size:"),
                            dbc.Input(id="img-size-input", type="number", value=64, min=32, max=512),
                        ], width=3),
                        dbc.Col([
                            dbc.Label("Workers:"),
                            dbc.Input(id="workers-input", type="number", value=4, min=1, max=16),
                        ], width=3),
                        dbc.Col([
                            dbc.Label(""),
                            dbc.Button("Load Dataset", id="load-dataset-btn", color="primary", className="mt-2"),
                        ], width=3)
                    ])
                ])
            ])
        ])
    ], className="mb-4"),
    
    # Model Selection Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Model Selection"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Label("Model Path:"),
                            dbc.Input(id="model-path-input", type="text", placeholder="path/to/model.ckpt"),
                        ], width=6),
                        dbc.Col([
                            dbc.Label("Model Description:"),
                            dbc.Input(id="model-desc-input", type="text", placeholder="e.g., Baseline Model"),
                        ], width=6)
                    ]),
                    dbc.Row([
                        dbc.Col([
                            dbc.Button("Add Model", id="add-model-btn", color="success", className="mt-2"),
                            dbc.Button("Evaluate All", id="evaluate-all-btn", color="primary", className="mt-2 ms-2"),
                            dbc.Button("Clear All", id="clear-all-btn", color="danger", className="mt-2 ms-2"),
                        ])
                    ])
                ])
            ])
        ])
    ], className="mb-4"),
    
    # Model List
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Selected Models"),
                dbc.CardBody([
                    html.Div(id="model-list")
                ])
            ])
        ])
    ], className="mb-4"),
    
    # Results Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Evaluation Results"),
                dbc.CardBody([
                    html.Div(id="results-content")
                ])
            ])
        ])
    ])
])


@app.callback(
    Output("model-list", "children"),
    [Input("add-model-btn", "n_clicks")],
    [State("model-path-input", "value"), State("model-desc-input", "value")]
)
def add_model(n_clicks, model_path, model_desc):
    """Add a model to the evaluation list."""
    if n_clicks and model_path and model_desc:
        # Store model info in a global variable or session state
        # For simplicity, we'll use a file-based approach
        models_file = "selected_models.json"
        
        if os.path.exists(models_file):
            with open(models_file, 'r') as f:
                models = json.load(f)
        else:
            models = []
        
        models.append({
            "path": model_path,
            "description": model_desc
        })
        
        with open(models_file, 'w') as f:
            json.dump(models, f, indent=2)
        
        # Clear inputs
        return [
            dbc.Table([
                html.Thead([
                    html.Tr([html.Th("Model Path"), html.Th("Description"), html.Th("Actions")])
                ]),
                html.Tbody([
                    html.Tr([
                        html.Td(m["path"]),
                        html.Td(m["description"]),
                        html.Td([
                            dbc.Button("Remove", size="sm", color="danger", 
                                     id={"type": "remove-btn", "index": i})
                        ])
                    ]) for i, m in enumerate(models)
                ])
            ], striped=True, bordered=True, hover=True)
        ]
    
    # Load existing models
    models_file = "selected_models.json"
    if os.path.exists(models_file):
        with open(models_file, 'r') as f:
            models = json.load(f)
        
        return [
            dbc.Table([
                html.Thead([
                    html.Tr([html.Th("Model Path"), html.Th("Description"), html.Th("Actions")])
                ]),
                html.Tbody([
                    html.Tr([
                        html.Td(m["path"]),
                        html.Td(m["description"]),
                        html.Td([
                            dbc.Button("Remove", size="sm", color="danger", 
                                     id={"type": "remove-btn", "index": i})
                        ])
                    ]) for i, m in enumerate(models)
                ])
            ], striped=True, bordered=True, hover=True)
        ]
    
    return "No models selected yet."


@app.callback(
    Output("results-content", "children"),
    [Input("evaluate-all-btn", "n_clicks"), Input("load-dataset-btn", "n_clicks")],
    [State("manifest-input", "value"), State("img-root-input", "value"),
     State("batch-size-input", "value"), State("img-size-input", "value"), State("workers-input", "value")]
)
def evaluate_models(eval_clicks, load_clicks, manifest, img_root, batch_size, img_size, workers):
    """Evaluate all selected models."""
    global evaluator, current_results, dataset_info
    
    ctx = callback_context
    if not ctx.triggered:
        return "Configure dataset and select models to evaluate."
    
    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
    
    if trigger_id == "load-dataset-btn":
        if not manifest:
            return dbc.Alert("Please provide a validation manifest path.", color="warning")
        
        try:
            # Create dataset
            transforms = make_eval_transforms(img_size)
            dataset = EllipseDataset(manifest, img_root=img_root)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
            
            dataset_info = {
                "total_samples": len(dataset),
                "manifest": manifest,
                "img_root": img_root,
                "batch_size": batch_size,
                "img_size": img_size
            }
            
            return dbc.Alert(f"Dataset loaded successfully! {len(dataset)} samples ready for evaluation.", color="success")
            
        except Exception as e:
            return dbc.Alert(f"Error loading dataset: {str(e)}", color="danger")
    
    elif trigger_id == "evaluate-all-btn":
        if not dataset_info:
            return dbc.Alert("Please load the dataset first.", color="warning")
        
        models_file = "selected_models.json"
        if not os.path.exists(models_file):
            return dbc.Alert("No models selected. Please add models first.", color="warning")
        
        with open(models_file, 'r') as f:
            models = json.load(f)
        
        if not models:
            return dbc.Alert("No models selected. Please add models first.", color="warning")
        
        try:
            # Initialize evaluator
            evaluator = EllipseEvaluator()
            
            # Create dataset and dataloader
            transforms = make_eval_transforms(dataset_info["img_size"])
            dataset = EllipseDataset(dataset_info["manifest"], 
                                   img_root=dataset_info["img_root"], 
                                   transforms=transforms)
            dataloader = DataLoader(dataset, batch_size=dataset_info["batch_size"], 
                                  shuffle=False, num_workers=4)
            
            # Evaluate each model
            results = []
            for model_info in models:
                try:
                    model = evaluator.load_model(model_info["path"])
                    result = evaluator.evaluate_model(model, dataloader, model_info["description"])
                    results.append(result)
                except Exception as e:
                    results.append({
                        "model_name": model_info["description"],
                        "error": str(e)
                    })
            
            current_results = results
            
            # Generate results display
            return generate_results_display(results)
            
        except Exception as e:
            return dbc.Alert(f"Error during evaluation: {str(e)}", color="danger")
    
    return "Ready to evaluate models."


def generate_results_display(results):
    """Generate the results display with tables and charts."""
    if not results:
        return "No results to display."
    
    # Filter out error results
    valid_results = [r for r in results if "error" not in r]
    error_results = [r for r in results if "error" in r]
    
    if not valid_results:
        return dbc.Alert("No models were successfully evaluated.", color="danger")
    
    # Create summary
    summary = dbc.Card([
        dbc.CardHeader("Evaluation Summary"),
        dbc.CardBody([
            html.P(f"Models Evaluated: {len(valid_results)}"),
            html.P(f"Total Samples: {valid_results[0]['total_samples']}"),
            html.P(f"Ellipse Samples: {valid_results[0]['ellipse_samples']}"),
            html.P(f"Errors: {len(error_results)}") if error_results else None
        ])
    ], className="mb-4")
    
    # Classification metrics table
    cls_data = []
    for result in valid_results:
        cls_data.append({
            "Model": result["model_name"],
            "Accuracy": f"{result['classification']['accuracy']:.3f}",
            "Balanced Accuracy": f"{result['classification']['balanced_accuracy']:.3f}",
            "Precision": f"{result['classification']['precision']:.3f}",
            "Recall": f"{result['classification']['recall']:.3f}",
            "F1 Score": f"{result['classification']['f1']:.3f}",
            "PR-AUC": f"{result['classification']['pr_auc']:.3f}"
        })
    
    cls_table = dbc.Card([
        dbc.CardHeader("Classification Performance"),
        dbc.CardBody([
            dash_table.DataTable(
                data=cls_data,
                columns=[{"name": i, "id": i} for i in cls_data[0].keys()],
                export_format="csv",
                style_cell={'textAlign': 'left'},
                style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'}
            )
        ])
    ], className="mb-4")
    
    # Regression metrics table
    reg_data = []
    for result in valid_results:
        ellipse = result['ellipse_regression']
        reg_data.append({
            "Model": result["model_name"],
            "Center MAE (px)": f"{ellipse['center_errors']['mean']:.2f} ± {ellipse['center_errors']['std']:.2f}",
            "Norm Center MAE": f"{ellipse['center_errors_normalized']['mean']:.3f} ± {ellipse['center_errors_normalized']['std']:.3f}",
            "Axis A Error (%)": f"{ellipse['axis_a_errors']['mean']:.1f} ± {ellipse['axis_a_errors']['std']:.1f}",
            "Axis B Error (%)": f"{ellipse['axis_b_errors']['mean']:.1f} ± {ellipse['axis_b_errors']['std']:.1f}",
            "Angle Error (deg)": f"{ellipse['angle_errors']['mean']:.1f} ± {ellipse['angle_errors']['std']:.1f}",
            "IoU": f"{ellipse['iou_scores']['mean']:.3f} ± {ellipse['iou_scores']['std']:.3f}",
            "Dice": f"{ellipse['dice_scores']['mean']:.3f} ± {ellipse['dice_scores']['std']:.3f}",
            "Chamfer (px)": f"{ellipse['chamfer_distances']['mean']:.2f} ± {ellipse['chamfer_distances']['std']:.2f}"
        })
    
    reg_table = dbc.Card([
        dbc.CardHeader("Ellipse Regression Performance"),
        dbc.CardBody([
            dash_table.DataTable(
                data=reg_data,
                columns=[{"name": i, "id": i} for i in reg_data[0].keys()],
                export_format="csv",
                style_cell={'textAlign': 'left'},
                style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'}
            )
        ])
    ], className="mb-4")
    
    # Performance comparison charts
    charts = create_performance_charts(valid_results)
    
    return [summary, cls_table, reg_table, charts]


def create_performance_charts(results):
    """Create performance comparison charts."""
    if len(results) < 2:
        return html.Div()
    
    # Classification metrics chart
    models = [r["model_name"] for r in results]
    accuracy = [r["classification"]["accuracy"] for r in results]
    f1 = [r["classification"]["f1"] for r in results]
    
    cls_fig = go.Figure()
    cls_fig.add_trace(go.Bar(name="Accuracy", x=models, y=accuracy))
    cls_fig.add_trace(go.Bar(name="F1 Score", x=models, y=f1))
    cls_fig.update_layout(title="Classification Performance Comparison", 
                         xaxis_title="Models", yaxis_title="Score")
    
    # Regression metrics chart
    center_mae = [r["ellipse_regression"]["center_errors"]["mean"] for r in results]
    angle_error = [r["ellipse_regression"]["angle_errors"]["mean"] for r in results]
    iou = [r["ellipse_regression"]["iou_scores"]["mean"] for r in results]
    
    reg_fig = go.Figure()
    reg_fig.add_trace(go.Bar(name="Center MAE (px)", x=models, y=center_mae))
    reg_fig.add_trace(go.Bar(name="Angle Error (deg)", x=models, y=angle_error))
    reg_fig.add_trace(go.Bar(name="IoU", x=models, y=iou))
    reg_fig.update_layout(title="Regression Performance Comparison", 
                         xaxis_title="Models", yaxis_title="Score")
    
    return dbc.Card([
        dbc.CardHeader("Performance Comparison Charts"),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([dcc.Graph(figure=cls_fig)], width=6),
                dbc.Col([dcc.Graph(figure=reg_fig)], width=6)
            ])
        ])
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Interactive Dash app for model evaluation')
    parser.add_argument('--host', default='127.0.0.1', help='Host to run the app on')
    parser.add_argument('--port', type=int, default=8050, help='Port to run the app on')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode')
    
    args = parser.parse_args()
    
    print(f"Starting Ellipse Detection Model Evaluator...")
    print(f"Access the app at: http://{args.host}:{args.port}")
    
    app.run(host=args.host, port=args.port, debug=args.debug)