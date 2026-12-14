"""Paired RGBT-CC images with full-resolution point targets."""

import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def random_crop(height, width, crop_h, crop_w):
    if height < crop_h or width < crop_w:
        raise ValueError("The training crop exceeds the input size.")
    return random.randrange(height - crop_h + 1), random.randrange(width - crop_w + 1), crop_h, crop_w


def _standardize(bgr, mean, std):
    image = torch.from_numpy(np.ascontiguousarray(bgr.transpose(2, 0, 1))).float().div_(255)
    return image.sub_(image.new_tensor(mean)[:, None, None]).div_(image.new_tensor(std)[:, None, None])


def visible(image):
    return _standardize(image, (0.407, 0.389, 0.396), (0.241, 0.246, 0.242))


def infrared(image):
    return _standardize(image, (0.492, 0.168, 0.430), (0.317, 0.174, 0.191))


def illumination(image):
    h, w = image.shape[:2]
    # The HSV value channel equals the largest of the three channel intensities.
    value = cv2.resize(image.max(axis=-1), (w // 8, h // 8), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(value / 255.0)


def coordinates(path):
    """Read head positions, ignoring the optional third column of prepared training targets."""
    pts = np.load(path, allow_pickle=False)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"Expected (x, y) point annotations in {path}")
    return pts[:, :2]


class PairedImages(Dataset):
    """Read one split of prepared data in <id>_{RGB.jpg,T.jpg,GT.npy} format."""

    def __init__(self, split):
        self.gt_list = sorted(Path(split).glob("*_GT.npy"))
        if not self.gt_list:
            raise FileNotFoundError(f"No point annotations under {split}")

    def __len__(self):
        return len(self.gt_list)

    def __getitem__(self, i):
        path = self.gt_list[i]
        name = path.name[:-7]
        rgb, thermal = (cv2.imread(str(path.with_name(name + ending))) for ending in ("_RGB.jpg", "_T.jpg"))
        if rgb is None or thermal is None or rgb.shape != thermal.shape:
            raise ValueError(f"Missing or misaligned pair for {path}")
        h, w = rgb.shape[:2]
        if h % 8 or w % 8:
            raise ValueError(f"Image dimensions must be divisible by eight for {path}")
        xy = coordinates(path).astype(np.int64)
        xy = xy[((xy >= 0) & (xy < (w, h))).all(axis=1)]
        reference = np.zeros((h, w), dtype=np.float64)
        reference[xy[:, 1], xy[:, 0]] = 1
        return [visible(rgb), infrared(thermal)], reference, name, illumination(rgb)


def prepare_pair(annotation, destination):
    """Convert one raw RGBT-CC pair into the JPEG and point format used for training."""
    annotation = Path(annotation)
    xy = np.asarray(json.loads(annotation.read_text(encoding="utf-8"))["points"],
                    dtype=np.float64).reshape(-1, 2)
    key = annotation.name[:-8]
    for suffix in ("_RGB.jpg", "_T.jpg"):
        image_file = annotation.with_name(key + suffix)
        pixels = cv2.imread(str(image_file))
        if pixels is None:
            raise FileNotFoundError(image_file)
        # Preserve the channel order and JPEG quality of the prepared training images.
        ready = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        if not cv2.imwrite(str(destination / image_file.name), ready, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Failed to write {image_file.name}")
    np.save(destination / (key + "_GT.npy"), xy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the three official RGBT-CC splits.")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    splits = {name: sorted((args.raw / name).glob("*_GT.json")) for name in ("train", "val", "test")}
    for name, files in splits.items():
        if not files:
            parser.error(f"Missing raw annotations in {args.raw / name}")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output folder to protect existing data.")
    for name, files in splits.items():
        destination = args.output / name
        destination.mkdir(parents=True, exist_ok=True)
        for annotation in files:
            prepare_pair(annotation, destination)
        print(f"{name}  {len(files)} pairs")
