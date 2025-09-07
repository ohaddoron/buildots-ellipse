#!/usr/bin/env python3
"""
Configuration classes for the ellipse classifier project.
Replaces magic numbers and long parameter lists with structured configuration.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union
from pathlib import Path


# =============================================================================
# Constants
# =============================================================================

class ModelConstants:
    """Constants related to model architecture."""
    
    # VGG16 Backbone
    VGG16_FEATURE_MAPS = 512
    VGG16_SPATIAL_SIZE = 7
    VGG16_OUTPUT_SIZE = VGG16_FEATURE_MAPS * VGG16_SPATIAL_SIZE * VGG16_SPATIAL_SIZE  # 25088
    
    # Network Architecture
    SHARED_LAYER_SIZE = 1028
    CLASSIFICATION_LAYER_SIZE = 256
    REGRESSION_LAYER_SIZE = 256
    DROPOUT_RATE = 0.3
    DROPOUT_RATE_HEAD = 0.2
    
    # Ellipse Parameters
    ELLIPSE_PARAMS = 6  # [x, y, log(a), log(b), sin(2θ), cos(2θ)]
    MAX_ELLIPSES_DEFAULT = 3


class DataConstants:
    """Constants related to data processing."""
    
    # Image Processing
    DEFAULT_IMG_SIZE = 224
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    # Filtering
    CIRCULARITY_THRESHOLD_DEFAULT = 0.9
    SUPPORTED_FILTERS = ['sobel', 'canny', 'adaptive', 'laplacian', 'bilateral', 'gaussian', 'otsu']
    
    # Data Loading
    DEFAULT_BATCH_SIZE = 32
    DEFAULT_NUM_WORKERS = 4


class TrainingConstants:
    """Constants related to training."""
    
    # Default Hyperparameters
    DEFAULT_LEARNING_RATE = 3e-4
    DEFAULT_WEIGHT_DECAY = 1e-4
    DEFAULT_EPOCHS = 25
    DEFAULT_BATCH_SIZE = 64
    
    # Loss Weights
    DEFAULT_LAMBDA_REG = 1.0
    DEFAULT_W_CENTER = 1.0
    DEFAULT_W_AXES = 1.0
    DEFAULT_W_ANGLE = 1.0
    DEFAULT_LAMBDA_RANKING = 0.5
    
    # Training Phases
    PHASE1 = "phase1"
    PHASE2 = "phase2"
    DEFAULT_ANGLE_WARMUP_EPOCHS = 10


# =============================================================================
# Configuration Classes
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    
    backbone: str = "vgg16_bn"
    pretrained: bool = True
    max_ellipses: int = ModelConstants.MAX_ELLIPSES_DEFAULT
    ranking_strategy: str = "learned"
    
    # Architecture parameters
    shared_layer_size: int = ModelConstants.SHARED_LAYER_SIZE
    classification_layer_size: int = ModelConstants.CLASSIFICATION_LAYER_SIZE
    regression_layer_size: int = ModelConstants.REGRESSION_LAYER_SIZE
    dropout_rate: float = ModelConstants.DROPOUT_RATE
    dropout_rate_head: float = ModelConstants.DROPOUT_RATE_HEAD


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    
    manifest_path: str
    img_root: Optional[str] = None
    batch_size: int = DataConstants.DEFAULT_BATCH_SIZE
    img_size: int = DataConstants.DEFAULT_IMG_SIZE
    num_workers: int = DataConstants.DEFAULT_NUM_WORKERS
    
    # Image preprocessing
    imagenet_mean: List[float] = field(default_factory=lambda: DataConstants.IMAGENET_MEAN.copy())
    imagenet_std: List[float] = field(default_factory=lambda: DataConstants.IMAGENET_STD.copy())


@dataclass
class FilterConfig:
    """Configuration for image filtering."""
    
    use_gradient_cleaning: bool = False
    gradient_cleaning_method: str = "sobel"
    exclude_circles: bool = False
    circle_threshold: float = DataConstants.CIRCULARITY_THRESHOLD_DEFAULT
    auto_detect_filters: bool = True
    
    # Validation
    def __post_init__(self):
        if self.gradient_cleaning_method not in DataConstants.SUPPORTED_FILTERS:
            raise ValueError(f"Unsupported filter method: {self.gradient_cleaning_method}. "
                           f"Supported methods: {DataConstants.SUPPORTED_FILTERS}")


@dataclass
class TrainingConfig:
    """Configuration for training."""
    
    # Data paths
    train_manifest: str
    val_manifest: str
    img_root: Optional[str] = None
    outdir: str = "runs"
    
    # Training parameters
    batch_size: int = TrainingConstants.DEFAULT_BATCH_SIZE
    epochs: int = TrainingConstants.DEFAULT_EPOCHS
    learning_rate: float = TrainingConstants.DEFAULT_LEARNING_RATE
    weight_decay: float = TrainingConstants.DEFAULT_WEIGHT_DECAY
    img_size: int = DataConstants.DEFAULT_IMG_SIZE
    num_workers: int = DataConstants.DEFAULT_NUM_WORKERS
    
    # Loss weights
    lambda_reg: float = TrainingConstants.DEFAULT_LAMBDA_REG
    w_center: float = TrainingConstants.DEFAULT_W_CENTER
    w_axes: float = TrainingConstants.DEFAULT_W_AXES
    w_angle: float = TrainingConstants.DEFAULT_W_ANGLE
    lambda_ranking: float = TrainingConstants.DEFAULT_LAMBDA_RANKING
    
    # Training phases
    training_phase: str = TrainingConstants.PHASE1
    angle_warmup_epochs: int = TrainingConstants.DEFAULT_ANGLE_WARMUP_EPOCHS
    circularity_threshold: float = DataConstants.CIRCULARITY_THRESHOLD_DEFAULT
    
    # Additional options
    use_huber: bool = False
    huber_delta: float = 1.0
    circularity_weight: bool = True
    min_circularity_weight: float = 0.1
    eps: float = 1e-8


@dataclass
class EvaluatorConfig:
    """Configuration for model evaluation."""
    
    manifest_path: str
    img_root: Optional[str] = None
    batch_size: int = DataConstants.DEFAULT_BATCH_SIZE
    img_size: int = DataConstants.DEFAULT_IMG_SIZE
    num_workers: int = DataConstants.DEFAULT_NUM_WORKERS
    device: Optional[str] = None
    compute_shape_metrics: bool = True


@dataclass
class FilterParser:
    """Utility class for parsing filter information from model descriptions."""
    
    @staticmethod
    def parse_from_description(model_name: str) -> tuple[bool, str]:
        """
        Parse filter configuration from model description.
        
        Expected format: "Model Name:filter_type" or "Model Name:None"
        Supported filter types: sobel, canny, adaptive, laplacian, bilateral, gaussian, otsu, None
        
        Args:
            model_name: Model name/description
            
        Returns:
            tuple: (use_gradient_cleaning, gradient_cleaning_method)
        """
        # Split by colon to get filter information
        parts = model_name.split(':')
        
        if len(parts) < 2:
            # No filter information in description
            return False, "sobel"
        
        filter_part = parts[-1].strip().lower()
        
        # Check for None or no filter
        if filter_part in ['none', 'no_filter', 'baseline', '']:
            return False, "sobel"
        
        # Check for supported filter types
        if filter_part in DataConstants.SUPPORTED_FILTERS:
            return True, filter_part
        
        # If filter type not recognized, default to no filtering
        raise ValueError(f"Unrecognized filter type '{filter_part}' in model name '{model_name}'. "
                        f"Supported filters: {DataConstants.SUPPORTED_FILTERS + ['none']}")


# =============================================================================
# Validation Functions
# =============================================================================

def validate_config(config: Union[ModelConfig, DataConfig, FilterConfig, TrainingConfig, EvaluatorConfig]) -> None:
    """Validate configuration parameters."""
    
    if isinstance(config, DataConfig):
        if config.batch_size <= 0:
            raise ValueError("Batch size must be positive")
        if config.img_size <= 0:
            raise ValueError("Image size must be positive")
        if config.num_workers < 0:
            raise ValueError("Number of workers cannot be negative")
    
    elif isinstance(config, TrainingConfig):
        if config.epochs <= 0:
            raise ValueError("Number of epochs must be positive")
        if config.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        if config.batch_size <= 0:
            raise ValueError("Batch size must be positive")
    
    elif isinstance(config, ModelConfig):
        if config.max_ellipses <= 0:
            raise ValueError("Max ellipses must be positive")
        if config.dropout_rate < 0 or config.dropout_rate > 1:
            raise ValueError("Dropout rate must be between 0 and 1")
        if config.dropout_rate_head < 0 or config.dropout_rate_head > 1:
            raise ValueError("Head dropout rate must be between 0 and 1")


# =============================================================================
# Factory Functions
# =============================================================================

def create_default_model_config() -> ModelConfig:
    """Create a default model configuration."""
    return ModelConfig()


def create_default_data_config(manifest_path: str) -> DataConfig:
    """Create a default data configuration."""
    return DataConfig(manifest_path=manifest_path)


def create_default_filter_config() -> FilterConfig:
    """Create a default filter configuration."""
    return FilterConfig()


def create_default_training_config(train_manifest: str, val_manifest: str) -> TrainingConfig:
    """Create a default training configuration."""
    return TrainingConfig(train_manifest=train_manifest, val_manifest=val_manifest)


def create_default_evaluator_config(manifest_path: str) -> EvaluatorConfig:
    """Create a default evaluator configuration."""
    return EvaluatorConfig(manifest_path=manifest_path)