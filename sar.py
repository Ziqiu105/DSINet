"""Spacing-aware reshaping for thermal density supervision in DSINet."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from dataset import PairedImages, random_crop, visible, infrared, illumination, coordinates


GRID = 8
COUNT_BOUNDS = (20, 25, 30, 40, np.inf)


def _image_geometry(path):
    """Count distinct annotated pixels and measure spacing in the full frame."""
    with Image.open(path.with_name(path.name[:-7] + "_RGB.jpg")) as image:
        width, height = image.size
    if width % GRID or height % GRID:
        raise ValueError(f"Expected dimensions divisible by {GRID}: {path}")
    xy = coordinates(path)
    valid = ((xy >= 0) & (xy < (width, height))).all(axis=1)
    xy = np.unique(xy[valid].astype(np.int64), axis=0)
    cells = xy[:, 0] // (width // GRID) + GRID * (xy[:, 1] // (height // GRID))
    counts = np.bincount(cells, minlength=GRID**2)
    spacing = np.full(GRID**2, np.nan)
    dense = np.flatnonzero(counts >= COUNT_BOUNDS[0])
    if dense.size:
        # Neighbors can lie outside the cell or outside the eventual crop.
        nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
        for cell in dense:
            spacing[cell] = np.median(nearest[cells == cell])
    return (width, height), counts.reshape(GRID, GRID), spacing.reshape(GRID, GRID)


def _rank_weights(counts, spacing):
    """Rank all training cells in each count range, averaging ranks for ties."""
    weights = np.where(counts >= COUNT_BOUNDS[0], 2, 1).astype(np.float32)
    for lo, hi in zip(COUNT_BOUNDS, COUNT_BOUNDS[1:]):
        mask = (counts >= lo) & (counts < hi)
        n = int(mask.sum())
        if n > 1:
            _, inverse, ties = np.unique(spacing[mask], return_inverse=True, return_counts=True)
            ranks = ties.cumsum() - (ties + 1) / 2
            weights[mask] = 2.5 - ranks[inverse] / (n - 1)
    return weights


def _crop_regions(counts, weights, width, height, left, top, size, stride):
    """Map each complete cell to fractions of the output bins along both axes."""
    def axis(length, offset):
        edges = np.arange(GRID + 1) * (length // GRID) - offset
        ids = np.flatnonzero((edges[:-1] >= 0) & (edges[1:] <= size))
        pixels = np.arange(0, size, stride)
        overlap = (np.minimum(edges[ids + 1, None], pixels + stride)
                   - np.maximum(edges[ids, None], pixels))
        return ids, np.maximum(overlap, 0).astype(np.float32) / stride

    y, rows = axis(height, top)
    x, cols = axis(width, left)
    return {
        "rows": torch.from_numpy(rows.repeat(len(x), axis=0)),
        "cols": torch.from_numpy(np.tile(cols, (len(y), 1))),
        "target": torch.from_numpy(counts[np.ix_(y, x)].ravel().astype(np.float32)),
        "weight": torch.from_numpy(weights[np.ix_(y, x)].ravel()),
    }


class CropSpacingDataset(PairedImages):
    """Paired 256-pixel crops with point targets and full-frame cell weights."""

    def __init__(self, data_root):
        train = Path(data_root) / "train"
        super().__init__(train)
        self.c_size, self.d_ratio = 256, 8
        self.sizes, counts, spacing = zip(*(_image_geometry(Path(p)) for p in self.gt_list))
        self.counts = np.stack(counts)
        self.weights = _rank_weights(self.counts, np.stack(spacing))

    def __getitem__(self, item):
        path = Path(self.gt_list[item])
        rgb = cv2.imread(str(path.with_name(path.name[:-7] + "_RGB.jpg")))
        thermal = cv2.imread(str(path.with_name(path.name[:-7] + "_T.jpg")))
        width, height = self.sizes[item]
        if rgb is None or thermal is None or rgb.shape != thermal.shape or rgb.shape[:2] != (height, width):
            raise ValueError(f"Missing or misaligned RGB/T pair: {path}")

        size = self.c_size
        top, left, _, _ = random_crop(height, width, size, size)
        region = _crop_regions(self.counts[item], self.weights[item], width, height,
                               left, top, size, self.d_ratio)
        crop = np.s_[top:top + size, left:left + size]
        rgb, thermal = rgb[crop], thermal[crop]
        # Keep the inclusive upper bound used for Bayesian point supervision.
        points = coordinates(path) - [left, top]
        points = points[((points >= 0) & (points <= size)).all(axis=1)]
        inputs = [visible(rgb), infrared(thermal)]
        return (inputs, torch.from_numpy(points).float(), float(min(width, height)),
                illumination(rgb), region)


def thermal_region_loss(pred_t, regions):
    """Mean weighted count error over complete cells in the thermal output."""
    losses = []
    for pred, region in zip(pred_t[:, 0], regions):
        if region["target"].numel() == 0:
            continue
        rows, cols, target, weight = (region[k].to(pred.device, dtype=pred.dtype)
                                      for k in ("rows", "cols", "target", "weight"))
        totals = ((rows @ pred) * cols).sum(dim=1)
        losses.append(weight * (totals - target).abs())
    return torch.cat(losses).mean() if losses else pred_t.sum() * 0
