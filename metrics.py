"""GAME and per-region counts, evaluated after density upsampling."""

import cv2
import numpy as np


def full_resolution(density, shape):
    h, w = shape
    grid = density[0, 0].detach().float().cpu().numpy()
    if (8 * grid.shape[0], 8 * grid.shape[1]) != (h, w):
        raise ValueError("Expected a stride-eight prediction.")
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC) / 64


def grid_counts(array, side=8):
    h, w = array.shape
    if h % side or w % side:
        raise ValueError("Grid cells must have equal sizes.")
    return array.reshape(side, h // side, side, w // side).sum(axis=(1, 3))


def game_scores(estimate, reference):
    """Compute per-image GAME(0 to 3) and the squared whole-image error."""
    scores = []
    for side in (1, 2, 4, 8):
        # Sum each contiguous image region and accumulate in row-major order.
        rows = np.vsplit(estimate, side)
        region_totals = [cell.sum() for row in rows for cell in np.hsplit(row, side)]
        target = grid_counts(reference, side).astype(np.float32).ravel()
        errors = np.abs(np.asarray(region_totals, dtype=np.float32) - target)
        scores.append(float(np.cumsum(errors, dtype=np.float32)[-1]))
    return scores, float(np.square(np.float32(scores[0])))
