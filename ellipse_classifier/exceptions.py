#!/usr/bin/env python3
"""
Custom exceptions for the ellipse classifier project.
Provides more specific error handling and better debugging information.
"""

from typing import Optional, Any


class EllipseClassifierError(Exception):
    """Base exception for all ellipse classifier related errors."""
    
    def __init__(self, message: str, details: Optional[Any] = None):
        super().__init__(message)
        self.message = message
        self.details = details
    
    def __str__(self) -> str:
        if self.details:
            return f"{self.message} (Details: {self.details})"
        return self.message


class ModelLoadingError(EllipseClassifierError):
    """Raised when model loading fails."""
    
    def __init__(self, checkpoint_path: str, reason: str, details: Optional[Any] = None):
        message = f"Failed to load model from {checkpoint_path}: {reason}"
        super().__init__(message, details)
        self.checkpoint_path = checkpoint_path
        self.reason = reason


class DeviceMismatchError(EllipseClassifierError):
    """Raised when there's a device mismatch between model and data."""
    
    def __init__(self, model_device: str, data_device: str, details: Optional[Any] = None):
        message = f"Device mismatch: model on {model_device}, data on {data_device}"
        super().__init__(message, details)
        self.model_device = model_device
        self.data_device = data_device


class FilterConfigurationError(EllipseClassifierError):
    """Raised when filter configuration is invalid."""
    
    def __init__(self, filter_method: str, reason: str, details: Optional[Any] = None):
        message = f"Invalid filter configuration for '{filter_method}': {reason}"
        super().__init__(message, details)
        self.filter_method = filter_method
        self.reason = reason


class DatasetError(EllipseClassifierError):
    """Raised when dataset operations fail."""
    
    def __init__(self, operation: str, reason: str, details: Optional[Any] = None):
        message = f"Dataset {operation} failed: {reason}"
        super().__init__(message, details)
        self.operation = operation
        self.reason = reason


class EvaluationError(EllipseClassifierError):
    """Raised when evaluation operations fail."""
    
    def __init__(self, model_name: str, reason: str, details: Optional[Any] = None):
        message = f"Evaluation failed for model '{model_name}': {reason}"
        super().__init__(message, details)
        self.model_name = model_name
        self.reason = reason


class ConfigurationError(EllipseClassifierError):
    """Raised when configuration is invalid."""
    
    def __init__(self, config_type: str, reason: str, details: Optional[Any] = None):
        message = f"Invalid {config_type} configuration: {reason}"
        super().__init__(message, details)
        self.config_type = config_type
        self.reason = reason


class RankingStrategyError(EllipseClassifierError):
    """Raised when ranking strategy is invalid or incompatible."""
    
    def __init__(self, strategy: str, reason: str, details: Optional[Any] = None):
        message = f"Invalid ranking strategy '{strategy}': {reason}"
        super().__init__(message, details)
        self.strategy = strategy
        self.reason = reason


class CheckpointError(EllipseClassifierError):
    """Raised when checkpoint operations fail."""
    
    def __init__(self, checkpoint_path: str, operation: str, reason: str, details: Optional[Any] = None):
        message = f"Checkpoint {operation} failed for {checkpoint_path}: {reason}"
        super().__init__(message, details)
        self.checkpoint_path = checkpoint_path
        self.operation = operation
        self.reason = reason


class MetricsError(EllipseClassifierError):
    """Raised when metrics calculation fails."""
    
    def __init__(self, metric_name: str, reason: str, details: Optional[Any] = None):
        message = f"Metrics calculation failed for '{metric_name}': {reason}"
        super().__init__(message, details)
        self.metric_name = metric_name
        self.reason = reason


class DataProcessingError(EllipseClassifierError):
    """Raised when data processing operations fail."""
    
    def __init__(self, operation: str, reason: str, details: Optional[Any] = None):
        message = f"Data processing {operation} failed: {reason}"
        super().__init__(message, details)
        self.operation = operation
        self.reason = reason


# =============================================================================
# Exception Context Managers
# =============================================================================

class ErrorContext:
    """Context manager for adding context to exceptions."""
    
    def __init__(self, context: str):
        self.context = context
        self.original_exception = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            if isinstance(exc_val, EllipseClassifierError):
                # Add context to existing custom exception
                exc_val.message = f"[{self.context}] {exc_val.message}"
            else:
                # Wrap other exceptions
                raise EllipseClassifierError(f"[{self.context}] {str(exc_val)}") from exc_val
        return False


# =============================================================================
# Utility Functions
# =============================================================================

def handle_model_loading_error(checkpoint_path: str, error: Exception) -> ModelLoadingError:
    """Convert various model loading errors to ModelLoadingError."""
    
    if isinstance(error, FileNotFoundError):
        return ModelLoadingError(checkpoint_path, "Checkpoint file not found", str(error))
    elif isinstance(error, RuntimeError) and "state_dict" in str(error):
        return ModelLoadingError(checkpoint_path, "State dict mismatch", str(error))
    elif isinstance(error, KeyError):
        return ModelLoadingError(checkpoint_path, "Missing required keys in checkpoint", str(error))
    else:
        return ModelLoadingError(checkpoint_path, "Unknown error", str(error))


def handle_device_error(model_device: str, data_device: str, error: Exception) -> DeviceMismatchError:
    """Convert device-related errors to DeviceMismatchError."""
    
    return DeviceMismatchError(model_device, data_device, str(error))


def handle_filter_error(filter_method: str, error: Exception) -> FilterConfigurationError:
    """Convert filter-related errors to FilterConfigurationError."""
    
    return FilterConfigurationError(filter_method, str(error))


def handle_dataset_error(operation: str, error: Exception) -> DatasetError:
    """Convert dataset-related errors to DatasetError."""
    
    return DatasetError(operation, str(error))


def handle_evaluation_error(model_name: str, error: Exception) -> EvaluationError:
    """Convert evaluation-related errors to EvaluationError."""
    
    return EvaluationError(model_name, str(error))