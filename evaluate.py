"""Evaluate one DSINet checkpoint on RGBT-CC."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import load_model
from dataset import PairedImages
from metrics import full_resolution, grid_counts, game_scores


@torch.inference_mode()
def validate(model, val_loader, device):
    model.eval()
    errors = []
    for images, target, _, value in val_loader:
        fused = model([im.to(device) for im in images], value.to(device))[2]
        full = full_resolution(fused, target.shape[-2:])
        errors.append(abs(float(full.sum()) - target.sum().item()))
    if not errors:
        raise ValueError("No validation images found.")
    return float(np.mean(errors))


def metrics(game, square_error, truth, prediction):
    game = np.asarray(game, dtype=np.float64)
    truth = np.asarray(truth)
    error = truth - np.asarray(prediction, dtype=np.float64)
    dense = truth >= 20
    if not np.isfinite(error).all() or not np.isfinite(game).all():
        raise FloatingPointError("Nonfinite predictions.")
    result = {"images": len(truth), "MAE": float(game[:, 0].mean()),
              "RMSE": float(np.sqrt(np.mean(square_error, dtype=np.float64)))}
    for level in range(1, 4):
        result[f"GAME({level})"] = float(game[:, level].mean())
    result["dense_cells"] = int(dense.sum())
    if dense.any():
        result["dense_MAE"] = float(np.abs(error[dense]).mean())
        result["dense_U"] = float(error[dense].mean())
    for lo, hi in ((20, 25), (25, 30), (30, 40), (40, np.inf)):
        cells = (truth >= lo) & (truth < hi)
        if cells.any():
            label = f"{lo}-{hi - 1}" if np.isfinite(hi) else "40+"
            result[f"MAE_{label}"] = float(np.abs(error[cells]).mean())
    return result


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    game, squared, truth, prediction = [], [], [], []
    for images, target, _, value in loader:
        fused = model([im.to(device) for im in images], value.to(device))[2].cpu()
        gt = target[0].numpy()
        full = full_resolution(fused, gt.shape)
        scores, mse = game_scores(full, gt)
        game.append(scores)
        squared.append(mse)
        truth.append(grid_counts(gt))
        prediction.append(grid_counts(full))
    if not truth:
        raise ValueError("No test images found. Check the dataset path.")
    return metrics(game, squared, truth, prediction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="RGBT-CC root containing test/")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    dataset = PairedImages(args.data / "test")
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = load_model(args.checkpoint, args.device)
    print(json.dumps(evaluate(model, loader, args.device), indent=2, allow_nan=False))
