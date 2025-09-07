#!/usr/bin/env python3
"""
Unified evaluation module for ellipse detection models.
Provides comprehensive evaluation capabilities for both CLI and web interfaces.
Now uses PyTorch Lightning conventions for better consistency and performance.
"""

import warnings

# Import Lightning-based evaluator as the main evaluator
from .lightning_evaluator import LightningEllipseEvaluator

warnings.filterwarnings('ignore')


class EllipseEvaluator(LightningEllipseEvaluator):
    """
    Comprehensive evaluator for ellipse detection models.
    
    This is now a wrapper around LightningEllipseEvaluator that uses
    PyTorch Lightning conventions for model loading, inference, and evaluation.
    
    Benefits of using Lightning:
    - Consistent with training pipeline
    - Automatic device handling
    - Built-in validation loop
    - Better error handling
    - Automatic mixed precision support
    - Built-in progress tracking
    - Uses the same metrics as training
    - Automatic checkpoint loading
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize the evaluator using Lightning conventions."""
        super().__init__(*args, **kwargs)