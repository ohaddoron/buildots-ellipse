#!/usr/bin/env python3
"""
Logging configuration for the ellipse classifier project.
Replaces print statements with proper structured logging.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for different log levels."""
    
    # Color codes
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'       # Reset
    }
    
    def format(self, record):
        # Add color to levelname
        if record.levelname in self.COLORS:
            record.levelname = f"{self.COLORS[record.levelname]}{record.levelname}{self.COLORS['RESET']}"
        
        return super().format(record)


class EllipseClassifierLogger:
    """Centralized logger for the ellipse classifier project."""
    
    _instance: Optional['EllipseClassifierLogger'] = None
    _logger: Optional[logging.Logger] = None
    
    def __new__(cls) -> 'EllipseClassifierLogger':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._logger is None:
            self._setup_logger()
    
    def _setup_logger(self):
        """Setup the logger with appropriate handlers and formatters."""
        
        # Create logger
        self._logger = logging.getLogger('ellipse_classifier')
        self._logger.setLevel(logging.INFO)
        
        # Clear any existing handlers
        self._logger.handlers.clear()
        
        # Create console handler with colors
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # Create colored formatter for console
        console_formatter = ColoredFormatter(
            fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        
        # Add console handler
        self._logger.addHandler(console_handler)
        
        # Prevent propagation to root logger
        self._logger.propagate = False
    
    def setup_file_logging(self, log_dir: Path, log_level: int = logging.DEBUG):
        """Setup file logging to a specific directory."""
        
        # Create log directory if it doesn't exist
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"ellipse_classifier_{timestamp}.log"
        
        # Create file handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        
        # Create detailed formatter for file
        file_formatter = logging.Formatter(
            fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(funcName)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        
        # Add file handler
        self._logger.addHandler(file_handler)
        
        self._logger.info(f"File logging enabled: {log_file}")
    
    def get_logger(self, name: str = 'ellipse_classifier') -> logging.Logger:
        """Get a logger instance."""
        return logging.getLogger(name)
    
    def set_level(self, level: int):
        """Set the logging level."""
        self._logger.setLevel(level)
        for handler in self._logger.handlers:
            handler.setLevel(level)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self._logger.debug(message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self._logger.info(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self._logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self._logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self._logger.critical(message, **kwargs)
    
    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        self._logger.exception(message, **kwargs)


# =============================================================================
# Convenience Functions
# =============================================================================

def get_logger(name: str = 'ellipse_classifier') -> logging.Logger:
    """Get a logger instance."""
    return EllipseClassifierLogger().get_logger(name)


def setup_logging(log_dir: Optional[Path] = None, level: int = logging.INFO) -> EllipseClassifierLogger:
    """Setup logging for the application."""
    
    logger_instance = EllipseClassifierLogger()
    
    if log_dir:
        logger_instance.setup_file_logging(log_dir)
    
    logger_instance.set_level(level)
    
    return logger_instance


# =============================================================================
# Specialized Loggers
# =============================================================================

class ModelLogger:
    """Specialized logger for model operations."""
    
    def __init__(self):
        self.logger = get_logger('ellipse_classifier.model')
    
    def model_loaded(self, model_name: str, device: str, checkpoint_path: str):
        """Log successful model loading."""
        self.logger.info(f"✅ Model '{model_name}' loaded successfully")
        self.logger.info(f"   📱 Device: {device}")
        self.logger.info(f"   📁 Checkpoint: {checkpoint_path}")
    
    def model_loading_failed(self, model_name: str, error: str):
        """Log model loading failure."""
        self.logger.error(f"❌ Failed to load model '{model_name}': {error}")
    
    def device_mismatch(self, model_device: str, data_device: str):
        """Log device mismatch."""
        self.logger.warning(f"⚠️ Device mismatch: model on {model_device}, data on {data_device}")
    
    def ranking_strategy_detected(self, model_name: str, strategy: str):
        """Log ranking strategy detection."""
        self.logger.info(f"🔍 Detected ranking strategy for '{model_name}': {strategy}")
    
    def filter_config_detected(self, model_name: str, use_cleaning: bool, method: str):
        """Log filter configuration detection."""
        if use_cleaning:
            self.logger.info(f"🔍 Detected filter configuration for '{model_name}': {method}")
        else:
            self.logger.info(f"🔍 No filter configuration detected for '{model_name}'")


class EvaluationLogger:
    """Specialized logger for evaluation operations."""
    
    def __init__(self):
        self.logger = get_logger('ellipse_classifier.evaluation')
    
    def evaluation_started(self, model_name: str, dataset_size: int):
        """Log evaluation start."""
        self.logger.info(f"🚀 Starting evaluation for '{model_name}'")
        self.logger.info(f"   📊 Dataset size: {dataset_size:,} samples")
    
    def evaluation_completed(self, model_name: str, accuracy: float, duration: float):
        """Log evaluation completion."""
        self.logger.info(f"✅ Evaluation completed for '{model_name}'")
        self.logger.info(f"   📈 Accuracy: {accuracy:.3f}")
        self.logger.info(f"   ⏱️ Duration: {duration:.2f}s")
    
    def evaluation_failed(self, model_name: str, error: str):
        """Log evaluation failure."""
        self.logger.error(f"❌ Evaluation failed for '{model_name}': {error}")
    
    def batch_processed(self, batch_idx: int, total_batches: int):
        """Log batch processing progress."""
        if batch_idx % 10 == 0:
            self.logger.info(f"   📦 Processing batch {batch_idx}/{total_batches}")
    
    def metrics_calculated(self, model_name: str, metrics: dict):
        """Log metrics calculation."""
        self.logger.info(f"📊 Metrics calculated for '{model_name}':")
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"   {metric_name}: {value:.3f}")
            else:
                self.logger.info(f"   {metric_name}: {value}")


class DataLogger:
    """Specialized logger for data operations."""
    
    def __init__(self):
        self.logger = get_logger('ellipse_classifier.data')
    
    def dataset_loaded(self, manifest_path: str, dataset_size: int, ellipse_count: int, line_count: int):
        """Log dataset loading."""
        self.logger.info(f"📊 Dataset loaded successfully")
        self.logger.info(f"   📁 Manifest: {manifest_path}")
        self.logger.info(f"   📈 Total samples: {dataset_size:,}")
        self.logger.info(f"   🔵 Ellipses: {ellipse_count:,}")
        self.logger.info(f"   📏 Lines: {line_count:,}")
    
    def filter_applied(self, filter_method: str, samples_processed: int):
        """Log filter application."""
        self.logger.info(f"🔧 Applied {filter_method} filter to {samples_processed:,} samples")
    
    def dataset_recreated(self, reason: str):
        """Log dataset recreation."""
        self.logger.info(f"🔄 Dataset recreated: {reason}")
    
    def data_loading_error(self, error: str):
        """Log data loading error."""
        self.logger.error(f"❌ Data loading error: {error}")


# =============================================================================
# Context Managers for Logging
# =============================================================================

class LogContext:
    """Context manager for adding context to log messages."""
    
    def __init__(self, logger: logging.Logger, context: str):
        self.logger = logger
        self.context = context
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"🚀 Starting {self.context}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = (datetime.now() - self.start_time).total_seconds()
        
        if exc_type is None:
            self.logger.info(f"✅ Completed {self.context} in {duration:.2f}s")
        else:
            self.logger.error(f"❌ Failed {self.context} after {duration:.2f}s: {exc_val}")


def log_context(context: str, logger: Optional[logging.Logger] = None):
    """Create a logging context manager."""
    if logger is None:
        logger = get_logger()
    return LogContext(logger, context)