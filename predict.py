"""Count people in one aligned RGB and thermal image pair."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from model import load_model
from dataset import visible, infrared, illumination
from metrics import full_resolution


@torch.inference_mode()
def predict(model, rgb_path, thermal_path, device):
    rgb = cv2.imread(str(rgb_path))
    thermal = cv2.imread(str(thermal_path))
    if rgb is None or thermal is None:
        raise FileNotFoundError("Could not read the RGB or thermal image.")
    if rgb.shape != thermal.shape:
        raise ValueError("The two images must have identical dimensions.")
    h, w = rgb.shape[:2]
    if h % 8 or w % 8:
        raise ValueError("Use aligned images with dimensions divisible by eight.")
    pair = [visible(rgb), infrared(thermal)]
    value = illumination(rgb)
    fused = model([t.unsqueeze(0).to(device) for t in pair], value.unsqueeze(0).to(device))[2]
    return full_resolution(fused, (h, w))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--thermal", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--density", type=Path, help="Save the full-resolution density as a NumPy array")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = load_model(args.checkpoint, args.device)
    density = predict(model, args.rgb, args.thermal, args.device)
    print(f"Count: {density.sum():.2f}")
    if args.density:
        np.save(args.density, density)
