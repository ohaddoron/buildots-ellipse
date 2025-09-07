"""
Pytest configuration and fixtures for ellipse classifier tests.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from typing import Generator
import sys

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def project_root_path() -> Path:
    """Get the project root path."""
    return Path(__file__).parent.parent


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for testing."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_manifest_content() -> str:
    """Sample manifest content for testing."""
    return """# Training images: is_ellipse center_x center_y angle axis_1 axis_2
images/sample1.jpg True, 100, 100, 45, 50, 30
images/sample2.jpg False, 0, 0, 0, 0, 0
images/sample3.jpg True, 150, 150, 90, 40, 25
"""


@pytest.fixture
def sample_manifest_file(temp_dir: Path, sample_manifest_content: str) -> Path:
    """Create a sample manifest file for testing."""
    manifest_path = temp_dir / "sample_manifest.txt"
    manifest_path.write_text(sample_manifest_content)
    return manifest_path


@pytest.fixture
def sample_images_dir(temp_dir: Path) -> Path:
    """Create a sample images directory for testing."""
    images_dir = temp_dir / "images"
    images_dir.mkdir()
    
    # Create dummy image files
    for i in range(3):
        image_path = images_dir / f"sample{i+1}.jpg"
        image_path.write_bytes(b"dummy_image_data")
    
    return images_dir


@pytest.fixture
def sample_checkpoint_path(temp_dir: Path) -> Path:
    """Create a dummy checkpoint file for testing."""
    checkpoint_path = temp_dir / "sample_model.ckpt"
    checkpoint_path.write_bytes(b"dummy_checkpoint_data")
    return checkpoint_path


@pytest.fixture
def mock_model_config():
    """Mock model configuration for testing."""
    from ellipse_classifier.config import ModelConfig
    return ModelConfig(
        backbone="vgg16_bn",
        pretrained=False,  # Use False for faster testing
        max_ellipses=3,
        ranking_strategy="learned"
    )


@pytest.fixture
def mock_data_config(sample_manifest_file: Path):
    """Mock data configuration for testing."""
    from ellipse_classifier.config import DataConfig
    return DataConfig(
        manifest_path=str(sample_manifest_file),
        batch_size=2,  # Small batch for testing
        img_size=64,   # Small size for testing
        num_workers=0  # No workers for testing
    )


@pytest.fixture
def mock_filter_config():
    """Mock filter configuration for testing."""
    from ellipse_classifier.config import FilterConfig
    return FilterConfig(
        use_gradient_cleaning=False,
        gradient_cleaning_method="sobel",
        exclude_circles=False,
        circle_threshold=0.9,
        auto_detect_filters=False
    )


@pytest.fixture
def mock_evaluator_config(sample_manifest_file: Path):
    """Mock evaluator configuration for testing."""
    from ellipse_classifier.config import EvaluatorConfig
    return EvaluatorConfig(
        manifest_path=str(sample_manifest_file),
        batch_size=2,
        img_size=64,
        num_workers=0,
        device="cpu",  # Use CPU for testing
        compute_shape_metrics=False
    )


@pytest.fixture
def mock_training_config(sample_manifest_file: Path):
    """Mock training configuration for testing."""
    from ellipse_classifier.config import TrainingConfig
    return TrainingConfig(
        train_manifest=str(sample_manifest_file),
        val_manifest=str(sample_manifest_file),
        batch_size=2,
        epochs=1,  # Single epoch for testing
        learning_rate=1e-3,
        img_size=64,
        num_workers=0
    )


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on file location."""
    for item in items:
        # Add markers based on file location
        if "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        elif "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        
        # Add slow marker for tests that might take time
        if "evaluation" in item.name or "training" in item.name:
            item.add_marker(pytest.mark.slow)