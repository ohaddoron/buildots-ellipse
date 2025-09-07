# ellipse_classifier/data.py
from __future__ import annotations
import os
from typing import List, Dict, Optional, Tuple, Union
from PIL import Image
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from .transforms import make_train_transforms, make_eval_transforms, normalize_params
from .config import DataConstants
from .logger import DataLogger
from .exceptions import DatasetError, DataProcessingError


def _parse_txt_manifest(path: str) -> List[Dict]:
    """
    Robust parser for lines like:
      <rel_path> <True/False>, cx, cy, angle_deg, axis_1, axis_2

    Skips header-ish lines such as:
      "Training images: is_ellipse center_x center_y angle axis_1 axis_2"
      "Testing images: ..."

    Accepts commas or spaces between tokens and cleans cases like "True," / "False,".
    """
    rows: List[Dict] = []

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            low = line.lower()
            # skip comments or header lines
            if low.startswith("training") or low.startswith("testing") or low.startswith("#"):
                continue

            # Split once to keep the path intact even if it contains slashes
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                # could be residual header fragment like "images:" → skip
                continue

            path_token, rest = parts[0], parts[1].strip()

            # Skip if still a header fragment like "images:"
            if path_token.endswith(":"):
                continue

            # Normalize commas to spaces, then split remaining fields
            rest = rest.replace(",", " ")
            toks = [t for t in rest.split() if t]

            if len(toks) == 0:
                # a path with no fields → skip
                continue

            # First field is the boolean flag (possibly "True," or "False,")
            flag = toks[0].strip().rstrip(",").lower()
            is_ellipse = (flag == "true")

            # Build row
            row: Dict = {"filepath": path_token, "label": 1 if is_ellipse else 0}

            if is_ellipse:
                # Expect: cx, cy, angle, axis1, axis2  (5 numbers)
                if len(toks) < 6:
                    # Not enough numeric fields; skip this malformed line
                    # (Alternatively, you could raise an error)
                    continue
                try:
                    cx = float(toks[1]); cy = float(toks[2])
                    theta = float(toks[3]); axis1 = float(toks[4]); axis2 = float(toks[5])
                except ValueError:
                    # Bad numeric parse; skip the line
                    continue

                row.update({"cx": cx, "cy": cy, "theta": theta, "a": axis1, "b": axis2})
            else:
                # For line images we ignore numeric params (masked out during loss)
                row.update({"cx": 0.0, "cy": 0.0, "theta": 0.0, "a": 0.0, "b": 0.0})

            rows.append(row)

    return rows


class EllipseDataset(Dataset):
    """
    TXT-only dataset:
      Each line: "<path> <True/False>, cx, cy, angle_deg, axis_1, axis_2"
      Header lines like "Training images:" / "Testing images:" are ignored.
    """
    def __init__(self, manifest: str, img_root: Optional[str] = None,
                 train: bool = True, img_size: int = DataConstants.DEFAULT_IMG_SIZE, 
                 exclude_circles: bool = False, circle_threshold: float = DataConstants.CIRCULARITY_THRESHOLD_DEFAULT,
                 use_gradient_cleaning: bool = False, gradient_cleaning_method: str = "sobel"):
        """
        Args:
            manifest: Path to the manifest file
            img_root: Root directory for images (optional)
            train: Whether to use training transforms
            img_size: Size to resize images to
            exclude_circles: If True, filter out near-circular ellipses
            circle_threshold: Threshold for circularity (min(a,b)/max(a,b) >= threshold = circle)
            use_gradient_cleaning: If True, apply gradient-based background cleaning
            gradient_cleaning_method: Method for gradient cleaning ("sobel", "laplacian", "canny")
        """
        self.img_root = img_root
        self.img_size = img_size
        self.tf = make_train_transforms(img_size) if train else make_eval_transforms(img_size)
        self.exclude_circles = exclude_circles
        self.circle_threshold = circle_threshold
        self.use_gradient_cleaning = use_gradient_cleaning
        self.gradient_cleaning_method = gradient_cleaning_method
        
        # Initialize logger
        self.logger = DataLogger()

        # Parse all items first
        try:
            all_items = _parse_txt_manifest(manifest)
        except Exception as e:
            raise DatasetError("loading", str(e)) from e
        
        # Filter out circles if requested
        if exclude_circles:
            self.items = self._filter_circles(all_items)
            self.logger.logger.info(f"Filtered dataset: {len(all_items)} -> {len(self.items)} items "
                                  f"(excluded {len(all_items) - len(self.items)} circles with threshold {circle_threshold})")
        else:
            self.items = all_items
            
        if len(self.items) == 0:
            raise DatasetError("loading", f"No valid rows parsed from TXT manifest: {manifest}")
        
        # Log dataset statistics
        ellipse_count = sum(1 for item in self.items if item["label"] == 1)
        line_count = len(self.items) - ellipse_count
        self.logger.dataset_loaded(manifest, len(self.items), ellipse_count, line_count)
    
    def _filter_circles(self, items: List[Dict]) -> List[Dict]:
        """Filter out near-circular ellipses based on axis ratio."""
        filtered_items = []
        
        for item in items:
            # Keep non-ellipse items (lines) as-is
            if item["label"] == 0:
                filtered_items.append(item)
                continue
                
            # For ellipses, check circularity
            a, b = item["a"], item["b"]
            if a <= 0 or b <= 0:
                # Skip invalid ellipses
                continue
                
            # Calculate circularity: min(a,b) / max(a,b)
            min_axis = min(a, b)
            max_axis = max(a, b)
            circularity = min_axis / max_axis
            
            # Keep only non-circular ellipses
            if circularity < self.circle_threshold:
                filtered_items.append(item)
                
        return filtered_items

    def _apply_gradient_cleaning(self, img: Image.Image) -> Image.Image:
        """Apply background removal while preserving foreground ellipses."""
        # Convert PIL to numpy array
        img_np = np.array(img)
        
        if self.gradient_cleaning_method == "sobel":
            # Convert to grayscale
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # Apply Sobel edge detection
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            # Compute gradient magnitude
            gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
            
            # Normalize to 0-1
            gradient_magnitude = gradient_magnitude / gradient_magnitude.max()
            
            # Create mask: keep areas with strong gradients (edges), remove smooth background
            mask = gradient_magnitude > 0.1  # Threshold for edge detection
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        elif self.gradient_cleaning_method == "laplacian":
            # Convert to grayscale
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # Apply Laplacian edge detection
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            
            # Take absolute value and normalize
            laplacian = np.abs(laplacian)
            laplacian = laplacian / laplacian.max()
            
            # Create mask: keep areas with strong Laplacian response (edges)
            mask = laplacian > 0.05  # Threshold for edge detection
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        elif self.gradient_cleaning_method == "canny":
            # Convert to grayscale
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
            
            # Apply Canny edge detection
            edges = cv2.Canny(blurred, 50, 150)
            
            # Dilate edges to create thicker mask
            kernel = np.ones((3, 3), np.uint8)
            edges_dilated = cv2.dilate(edges, kernel, iterations=1)
            
            # Create mask from edges
            mask = edges_dilated > 0
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        elif self.gradient_cleaning_method == "bilateral":
            # Use bilateral filter to smooth background while preserving edges
            smoothed = cv2.bilateralFilter(img_np, 9, 75, 75)
            
            # Compute difference between original and smoothed
            diff = cv2.absdiff(img_np, smoothed)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
            
            # Create mask: keep areas with significant difference (edges/foreground)
            mask = gray_diff > 10  # Threshold for significant difference
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        elif self.gradient_cleaning_method == "gaussian":
            # Use Gaussian blur to identify smooth background areas
            blurred = cv2.GaussianBlur(img_np, (15, 15), 0)
            
            # Compute difference between original and blurred
            diff = cv2.absdiff(img_np, blurred)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
            
            # Create mask: keep areas with significant difference (edges/foreground)
            mask = gray_diff > 15  # Threshold for significant difference
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        elif self.gradient_cleaning_method == "adaptive":
            # Adaptive thresholding approach
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # Apply adaptive thresholding
            adaptive_thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # Create mask from threshold
            mask = adaptive_thresh > 0
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        elif self.gradient_cleaning_method == "otsu":
            # Otsu's thresholding approach
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            # Apply Otsu's thresholding
            _, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Create mask from threshold
            mask = otsu_thresh > 0
            
            # Apply mask: set background to black, keep foreground
            cleaned_img = img_np.copy()
            cleaned_img[~mask] = [0, 0, 0]  # Set background to black
            
        else:
            # Default to original image if method not recognized
            cleaned_img = img_np
        
        # Convert back to PIL Image
        return Image.fromarray(cleaned_img)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        path = item["filepath"]
        if self.img_root and not os.path.isabs(path):
            path = os.path.join(self.img_root, path)

        img = Image.open(path).convert("RGB")
        
        # Apply gradient cleaning if requested
        if self.use_gradient_cleaning:
            img = self._apply_gradient_cleaning(img)
        
        # Get original dimensions
        w_orig, h_orig = img.size

        # Apply transforms (including resize to img_size)
        x = self.tf(img)
        
        y_cls = torch.tensor(int(item["label"]), dtype=torch.long)

        if y_cls.item() == 1:
            # Scale coordinates to match the resized image
            # The transforms resize to (img_size, img_size)
            scale_x = self.tf.transforms[0].size[0] / w_orig  # img_size / w_orig
            scale_y = self.tf.transforms[0].size[1] / h_orig  # img_size / h_orig
            
            # Scale the coordinates to match the resized image
            cx_scaled = float(item["cx"]) * scale_x
            cy_scaled = float(item["cy"]) * scale_y
            a_scaled = float(item["a"]) * scale_x
            b_scaled = float(item["b"]) * scale_y
            
            params = {
                "cx": cx_scaled,
                "cy": cy_scaled,
                "a": a_scaled,
                "b": b_scaled,
                "theta_deg": float(item["theta"]),
                "width": self.tf.transforms[0].size[0],  # img_size
                "height": self.tf.transforms[0].size[1],  # img_size
            }
            y_reg = normalize_params(params, self.tf.transforms[0].size[0], self.tf.transforms[0].size[1])
        else:
            y_reg = torch.zeros(6, dtype=torch.float32)

        return x, y_cls, y_reg, torch.tensor([w_orig, h_orig], dtype=torch.float32)
