# Architecture overview — NerveUS-Seg

## Purpose
Binary segmentation of nerve structures in ultrasound images with a U-Net / ResNet34 model, plus a record of augmentation and test-time-augmentation (TTA) experiments. Research/education; not a medical device and no regulatory claim is made in this repo.

## Module map
| Path | Role |
|---|---|
| `src/dataset.py` | `NerveDataset` (cv2 grayscale read, stacked to 3 channels); Albumentations train and val pipelines at 128x128 |
| `src/loss.py` | `DiceBCELoss` (Dice + BCE) |
| `src/metrics.py` | `dice_score`, `iou_score` |
| `src/train.py` | `find_pairs`, `split_pairs`, `set_seed`, `build_model`, epoch loops, CLI; saves best-by-val-Dice state dict |
| `src/predict.py` | Plain and TTA inference (`predict_tta` flip, `_elastic`, `_crop`, `_multiscale`) and `evaluate_tta` CLI |
| `src/visualize.py` | `plot_predictions` (image / ground truth / prediction) |
| `src/test_seed.py` | Self-check that equal seeds give equal epoch loss |
| `tests/test_core.py` | pytest suite on synthetic data (CPU, no dataset or pretrained-weight download) |
| `.github/workflows/ci.yml` | Runs `pytest tests` on CPU for pushes to `master` and PRs |

## Data flow
```
Kaggle image/{id}_{n}.tif + mask/{id}_{n}_mask.tif
  -> find_pairs (sorted) -> split_pairs (80/20, --val-side start|end)
  -> NerveDataset + Albumentations (Resize 128, HFlip, Elastic p=0.3, BrightnessContrast p=0.3, ImageNet norm)
  -> smp.Unet(resnet34, imagenet, 3ch in, 1 class, logits)
  -> DiceBCELoss, Adam lr 1e-3, StepLR (x0.5 / 4 epochs), 30 epochs default
  -> checkpoint when val Dice improves -> models/best_unet.pth
predict.py: checkpoint -> plain vs TTA variants -> val Dice per variant
```

## Key decisions (reasoning from code and history)
- **Dice + BCE loss**: README states BCE stabilises per-pixel gradients while Dice optimises overlap.
- **`num_workers=0` and `cv2.setNumThreads(0)`**: added 2026-09-15 to fix a Windows DataLoader hang.
- **Seeding includes Albumentations' own RNG**: Albumentations 2.x ignores global seeds; `get_train_transform(seed=...)`.
- **Plain inference recommended**: across 13 training runs no TTA variant consistently beat plain; multiscale TTA was checkpoint-dependent (README tally: helped 6, hurt 5 of 11).
- **`--val-side`**: added after recognising 13 checkpoints ranked on one fixed split is a multiple-comparisons setup.

## Constraints
Windows-safe loading (above); flat imports require running from repo root; data and checkpoints are not in git.

## Known limitations
- The headline Dice 0.6875 is tied to one slice-based, subject-block validation split; the opposite split gave about 0.72-0.74 for comparable seeds (README).
- No held-out test set; no subject-grouped k-fold (open in `to_do.md`).
- The shipped checkpoint is unseeded and cannot be reproduced; it has not been re-evaluated on the `end` split.
- Automated tests cover the code paths only on synthetic data (`tests/`, run by CI); they do not check model quality, and `src/test_seed.py` still needs the dataset. `requirements.txt` is unpinned `requirements.txt`.
- `models/best_unet.pth` is referenced by the README but is gitignored, so it is not in the repository.
