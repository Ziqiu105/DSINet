"""Train DSINet on RGBT-CC and save the checkpoint with the lowest validation MAE."""

import argparse
import json
from pathlib import Path
import random

from model import DSINet

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import PairedImages
from losses import PointSupervision
from sar import CropSpacingDataset, thermal_region_loss
from evaluate import validate


MAX_EPOCHS = 120
PATIENCE = 12
WORKERS = 4
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
LAMBDA_W = 0.1
LAMBDA_SAR = 1.5


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate(batch):
    # Stack images by modality, keeping variable-length annotations per crop.
    images, points, sizes, values, regions = zip(*batch)
    images = [torch.stack(tensors) for tensors in zip(*images)]
    return images, points, torch.tensor(sizes, dtype=torch.float32), torch.stack(values), regions


def train_epoch(model, loader, optimizer, objective, device, epoch):
    model.train()
    names = ("total", "rgb", "thermal", "fused", "weight_sum", "sar")
    totals = np.zeros(len(names), dtype=np.float64)
    for step, (images, points, sizes, values, regions) in enumerate(loader, 1):
        images = [x.to(device, non_blocking=True) for x in images]
        points = [p.to(device, non_blocking=True) for p in points]
        rgb, thermal, fused, w_rgb, w_t, light = model(images, values.to(device, non_blocking=True))
        prob = objective.posterior(points, sizes.to(device, non_blocking=True))
        rgb_loss, thermal_loss, fused_loss = [objective(prob, out) for out in (rgb, thermal, fused)]
        weight_sum = (light * w_rgb + w_t - 1).abs().mean()
        sar = thermal_region_loss(thermal, regions)
        loss = rgb_loss + thermal_loss + fused_loss + LAMBDA_W * weight_sum + LAMBDA_SAR * sar

        terms = torch.stack([loss, rgb_loss, thermal_loss, fused_loss, weight_sum, sar]).detach().cpu().numpy()
        if not np.isfinite(terms).all():
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}: {terms}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        totals += terms
        if step == 1 or step % 200 == 0:
            print(f"epoch={epoch} step={step}/{len(loader)} loss={terms[0]:.4f} sar={terms[-1]:.4f}", flush=True)
    return dict(zip(names, (totals / len(loader)).tolist()))


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("DSINet training requires CUDA.")
    device = torch.device("cuda")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    seed_all(args.seed)

    training = CropSpacingDataset(args.data)
    validation = PairedImages(args.data / "val")
    generator = torch.Generator()
    loader = DataLoader(training, batch_size=1, shuffle=True, generator=generator,
                        collate_fn=collate, num_workers=WORKERS, pin_memory=True)
    val_loader = DataLoader(validation, batch_size=1, shuffle=False, num_workers=WORKERS, pin_memory=True)
    model = DSINet(pretrained=args.pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    objective = PointSupervision().to(device)

    args.output.mkdir(parents=True, exist_ok=True)
    stem = "dsinet"
    checkpoint = args.output / f"{stem}.pt"
    history_path = args.output / f"{stem}_history.json"
    min_epochs = args.min_epochs
    config = dict(seed=args.seed, data=str(args.data), pretrained=str(args.pretrained),
                  max_epochs=MAX_EPOCHS, min_epochs=min_epochs, patience=PATIENCE,
                  workers=WORKERS, batch_size=1, crop_size=256, stride=8, optimizer="Adam",
                  learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                  lambda_w=LAMBDA_W, lambda_sar=LAMBDA_SAR)
    (args.output / f"{stem}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    history = []
    best_epoch, best_mae = 0, float("inf")
    for epoch in range(1, MAX_EPOCHS + 1):
        # Align shuffling, worker-generated random crops and model dropout for each epoch.
        epoch_seed = args.seed + 1000 * epoch
        seed_all(epoch_seed)
        generator.manual_seed(epoch_seed)
        losses = train_epoch(model, loader, optimizer, objective, device, epoch)
        mae = float(validate(model, val_loader, device))
        if not np.isfinite(mae):
            raise FloatingPointError(f"Nonfinite validation MAE at epoch {epoch}")
        if mae < best_mae:
            best_epoch, best_mae = epoch, mae
            tmp = checkpoint.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "seed": args.seed, "epoch": epoch}, tmp)
            tmp.replace(checkpoint)
        history.append(dict(epoch=epoch, train=losses, val_mae=mae, best_epoch=best_epoch, best_mae=best_mae))
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"epoch={epoch} val_MAE={mae:.4f} best_epoch={best_epoch} best_MAE={best_mae:.4f}", flush=True)
        if epoch >= min_epochs and epoch - best_epoch >= PATIENCE:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="RGBT-CC root with train and val directories")
    parser.add_argument("--pretrained", type=Path, required=True, help="ImageNet-22K Swin-B checkpoint")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--min-epochs", type=int, default=70)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    if not (1 <= args.min_epochs <= MAX_EPOCHS and 0 <= args.seed < 2**32 - 1000 * MAX_EPOCHS):
        parser.error("Invalid minimum epoch count or training seed.")
    train(args)
