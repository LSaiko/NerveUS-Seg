# Changelog — NerveUS-Seg

Keep-a-Changelog style; dates are commit dates from `git log`. No tagged releases.

## [Unreleased]
- Docs: add CI status, Python version and license badges to the top of `README.md`.
- Tests and CI: add `tests/` pytest suite (loss, metrics, dataset, split, train loop, TTA; synthetic data, CPU only, no downloads) and `.github/workflows/ci.yml` running it on push to `master` and on PRs.
- Docs: add `CLAUDE.md`, `Changelog.md`, `overview_architecture.md` (branch `docs/standard-docs`).

## 2026-09-18
### Added
- `--val-side {start,end}` in `train.py` and `predict.py` (`split_pairs`) to hold out the opposite validation slice and test ranking robustness.
- `to_do.md` tracking open items.
### Documented
- Val-split robustness check on seeds 7 and 123: ranking held, gap shrank 0.0196 to 0.0081, and absolute Dice rose about 0.04-0.06 under the `end` split. The 0.6875 headline is split-specific.

## 2026-09-16
### Added
- Multiscale TTA (`predict_tta_multiscale`), crop TTA (`predict_tta_crop`).
- `--seed` for reproducible training (`set_seed`, seeded Albumentations); full-scale reproducibility verified (README).
- MIT license, results table image.
### Changed
- Promoted a new ElasticTransform-trained checkpoint: val Dice 0.6875 plain (best in the project).
### Documented
- Seed sweeps (seeds 42, 1, 7, 2, 123, 3, 99, 2025): multiscale TTA helped 6 and hurt 5 of 11 checkpoints it was tried on; no TTA beat plain on the shipped checkpoint.
- RandomResizedCrop + 5-crop TTA: crop TTA helped its own model but the net result stayed below baseline.

## 2026-09-15
### Added
- TTA inference (flip) and `StepLR` scheduler: val Dice 0.6603 to 0.6752 (per commit message).
- Support for Kaggle raw TIFF layout (`find_pairs`).
### Fixed
- Windows DataLoader hang (`num_workers=0`, `cv2.setNumThreads(0)`).
### Reverted (negative results, documented)
- RandomRotate90 + D4 TTA, ElasticTransform + elastic-warp TTA: both hurt.

## 2026-08-12
### Added
- Initial U-Net nerve segmentation project: dataset, DiceBCE loss, training loop, metrics, visualization.
