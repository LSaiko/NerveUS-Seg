# CLAUDE.md — NerveUS-Seg

U-Net (ResNet34 encoder, `segmentation_models_pytorch`) for binary nerve segmentation on the Kaggle Ultrasound Nerve Segmentation dataset (128x128 inputs). A training and TTA-experiment repo: research/education only, not a medical device. See `README.md`, `overview_architecture.md`, `to_do.md`.

## Claude role
Maintainer / experiment assistant. No runtime Claude or LLM call exists in this repo.
- NEVER claim performance beyond what `README.md` records. The headline val Dice 0.6875 is specific to one fixed, slice-based validation split (README documents ~0.72-0.74 on the opposite slice). Unknown = `TODO`.
- NEVER commit data (`data/`), checkpoints (`models/*.pth`) or `logs/` (all in `.gitignore`).
- Record negative results as the history does (rotation, elastic-warp, crop TTA were tried and reported as not helping).

## Constraints found in code
- `num_workers=0` in every `DataLoader` (`src/train.py`, `src/test_seed.py`): Windows multiprocessing + cv2 deadlocks.
- `cv2.setNumThreads(0)` at import in `src/dataset.py`: avoids cv2/torch thread contention.
- Reproducibility: `set_seed` in `src/train.py` seeds `random`, `numpy`, `torch`, CUDA and sets cuDNN deterministic; the seed is also passed to `get_train_transform(seed=...)` because Albumentations 2.x has its own RNG.
- Validation split is `find_pairs` sorted order, first 20% held out (`--val-side start`) or last 20% (`--val-side end`). Filenames group frames by subject, so the split is by contiguous subject block.
- Existing code uses `os.path` and `glob`, not `pathlib`; there is no Pydantic and no secrets handling. Match the surrounding style when editing; do not mass-convert.

## Layout
```
src/dataset.py   NerveDataset, Albumentations train/val pipelines
src/loss.py      DiceBCELoss
src/metrics.py   dice_score, iou_score
src/train.py     set_seed, find_pairs, split_pairs, build_model, train/eval loop (CLI)
src/predict.py   plain + TTA (flip, elastic, crop, multiscale) evaluation (CLI)
src/visualize.py plot_predictions
src/test_seed.py seed-reproducibility self-check (script, not a pytest suite)
```

## Commands
```
pip install -r requirements.txt
python src/train.py --data-dir data/ultrasound-nerve-segmentation --epochs 30 --seed 42 [--val-side end]
python src/predict.py --checkpoint models/best_unet.pth [--val-side end]
python src/test_seed.py        # needs the dataset present; asserts same seed => identical epoch loss
```
```
pip install pytest
python -m pytest tests -q      # synthetic data, CPU, no downloads; run by .github/workflows/ci.yml
```
`tests/conftest.py` puts `src/` on `sys.path`; tests use `num_workers=0` and stub the pretrained encoder weights. There is no linter config. `requirements.txt` is unpinned.

## Conventions
Imports inside `src/` are flat (`from dataset import ...`), so run scripts from the repo root as `python src/<script>.py`. Tuning knobs are argparse flags with defaults (`--lr-step 4`, `--lr-gamma 0.5`, `--val-split 0.2`). Open items are tracked in `to_do.md`.
