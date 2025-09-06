from __future__ import annotations
from typing import Dict
import math
import torch
from torchvision import transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def make_train_transforms(img_size: int = 224):
    return T.Compose([
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def make_eval_transforms(img_size: int = 224):
    return T.Compose([
        T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def normalize_params(params: dict, img_w: int, img_h: int,
                     center_mode: str = "01") -> torch.Tensor:
    """
    Returns tensor: [cx_n, cy_n, log(a/W), log(b/H), sin(2θ), cos(2θ)]
    - Uses coherent axis representation: a = max_axis, b = max_axis - axis_diff
    - Ensures a ≥ b by construction
    - center_mode: "01" -> [0,1], "m11" -> [-1,1]
    """
    cx = float(params.get("cx", 0.0))
    cy = float(params.get("cy", 0.0))
    a  = max(float(params.get("a", 1e-6)), 1e-6)
    b  = max(float(params.get("b", 1e-6)), 1e-6)
    th = math.radians(float(params.get("theta_deg", 0.0)))  # radians

    # canonicalize: ensure a ≥ b; if swapped, add π/2 to θ
    if b > a:
        a, b = b, a
        th += math.pi / 2.0

    # wrap θ to [-π/2, π/2)
    th = ((th + math.pi/2) % math.pi) - math.pi/2

    # center normalization
    if center_mode == "01":
        cx_n = cx / max(img_w, 1)
        cy_n = cy / max(img_h, 1)
    elif center_mode == "m11":
        cx_n = 2.0 * (cx / max(img_w, 1)) - 1.0
        cy_n = 2.0 * (cy / max(img_h, 1)) - 1.0
    else:
        raise ValueError("center_mode must be '01' or 'm11'")

    # Coherent axis representation:
    # a = max_axis, b = max_axis - axis_diff
    # This ensures a >= b by construction
    max_axis = a
    axis_diff = a - b  # difference between axes
    
    # Normalize by image size and convert to log-space
    max_axis_norm = max_axis / max(img_w, 1)
    axis_diff_norm = axis_diff / max(img_w, 1)  # Use same normalization as max_axis
    
    la = math.log(max(max_axis_norm, 1e-8))
    lb = math.log(max((max_axis_norm - axis_diff_norm), 1e-8))

    # double-angle encoding
    s2 = math.sin(2.0 * th)
    c2 = math.cos(2.0 * th)

    return torch.tensor([cx_n, cy_n, la, lb, s2, c2], dtype=torch.float32)
