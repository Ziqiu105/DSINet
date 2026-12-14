# DSINet

**Dual-Stream Spacing-Aware and Illumination-Regularized Measurement Network for RGB-T Crowd Counting**

This standalone PyTorch implementation includes the dual-stream network, spacing-aware regional supervision, data preparation and evaluation.

## Installation

Use Python 3.12 in a fresh environment. Training requires a CUDA GPU. Prediction and evaluation also run on CPU.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Prediction

Use a prepared, spatially aligned RGB and thermal pair with height and width divisible by eight. The following command retrieves [dsinet.pt](https://github.com/Ziqiu105/DSINet/releases/download/v1.1/dsinet.pt) from this repository, verifies its SHA-256 digest and caches it locally.

```bash
python predict.py --checkpoint release --rgb sample_RGB.jpg --thermal sample_T.jpg --density density.npy
```

To use a local file, replace `--checkpoint release` with `--checkpoint checkpoints/dsinet.pt`. The density output is optional. The saved array has the same spatial dimensions as the input.

## Prepare RGBT-CC

Keep the official train, val and test splits. Each raw split contains `<id>_RGB.jpg`, `<id>_T.jpg` and `<id>_GT.json` with a `points` array. Use an empty output directory.

```bash
python dataset.py --raw /path/to/RGBT-CC --output data
```

The converter swaps the red and blue channels of both decoded images before JPEG encoding at quality 95 to match the prepared pairs. It saves head coordinates in `<id>_GT.npy` in (x, y) order. Skip conversion for prepared data.

```text
data/
  train/
    <id>_RGB.jpg
    <id>_T.jpg
    <id>_GT.npy
  val/
  test/
```

## Evaluation

```bash
python evaluate.py --data data --checkpoint release
```

This command evaluates one checkpoint and reports MAE, RMSE, GAME(1–3), dense-cell MAE, signed net undercount and MAE by dense count range. A positive net undercount indicates fewer predicted people than annotated people.

## Training

Initialize both encoders with the ImageNet-22K Swin-B checkpoint `swin_base_patch4_window12_384_22k.pth`. Place it in `checkpoints/` and run

```bash
python train.py --data data --pretrained checkpoints/swin_base_patch4_window12_384_22k.pth --output checkpoints/run
```

The expected SHA-256 digest is `70812ab6b0a7a38712409d13976df9431632466eaacf991d5e90d9a1e91f3ab1`. If the initialization file is attached to the [latest release](https://github.com/Ziqiu105/DSINet/releases/latest), `--pretrained release` retrieves it automatically. This initialization file is only needed for training.

The training script saves the configuration, per-epoch history and checkpoint with the lowest validation MAE. Use a separate output directory for each run.
