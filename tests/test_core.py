"""CPU-only tests on synthetic data: no dataset download, no GPU, no pretrained weights."""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import predict
import train
from dataset import IMG_SIZE, NerveDataset, get_train_transform, get_val_transform
from loss import DiceBCELoss
from metrics import dice_score, iou_score


class TinyNet(nn.Module):
    """Stand-in for the U-Net: 3ch in, 1ch logits out, same spatial size."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


@pytest.fixture
def pairs(tmp_path):
    """Kaggle layout: image/{id}_{n}.tif + mask/{id}_{n}_mask.tif, 10 pairs, 1 orphan image."""
    (tmp_path / "image").mkdir()
    (tmp_path / "mask").mkdir()
    rng = np.random.RandomState(0)
    for i in range(10):
        stem = f"1_{i}"
        cv2.imwrite(str(tmp_path / "image" / f"{stem}.tif"), rng.randint(0, 255, (60, 80), dtype=np.uint8))
        mask = np.zeros((60, 80), np.uint8)
        mask[20:40, 30:50] = 255
        cv2.imwrite(str(tmp_path / "mask" / f"{stem}_mask.tif"), mask)
    cv2.imwrite(str(tmp_path / "image" / "9_0.tif"), np.zeros((60, 80), np.uint8))  # no mask
    return train.find_pairs(str(tmp_path))


# --- loss / metrics ---
def test_loss_perfect_is_low_and_wrong_is_high():
    t = torch.ones(2, 1, 8, 8)
    fn = DiceBCELoss()
    assert fn(torch.full_like(t, 10.0), t).item() < 0.1
    assert fn(torch.full_like(t, -10.0), t).item() > 1.0


def test_loss_backward():
    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    DiceBCELoss()(logits, torch.ones(1, 1, 4, 4)).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_dice_iou_known_overlap():
    target = torch.zeros(1, 1, 4, 4)
    target[..., :2, :] = 1  # 8 px
    logits = torch.full((1, 1, 4, 4), -10.0)
    logits[..., :1, :] = 10.0  # predicts 4 px, all inside target
    assert dice_score(logits, target) == pytest.approx(2 * 4 / (4 + 8), abs=1e-3)
    assert iou_score(logits, target) == pytest.approx(4 / 8, abs=1e-3)


def test_dice_empty_both_is_one():
    assert dice_score(torch.full((1, 1, 4, 4), -10.0), torch.zeros(1, 1, 4, 4)) == pytest.approx(1.0, abs=1e-3)


# --- data ---
def test_find_pairs_skips_unmatched(pairs):
    assert len(pairs) == 10


def test_split_pairs_sides_are_disjoint(pairs):
    tr, va = train.split_pairs(pairs, 0.2, "start")
    assert len(va) == 2 and va == pairs[:2] and tr == pairs[2:]
    tr, va = train.split_pairs(pairs, 0.2, "end")
    assert va == pairs[-2:] and tr == pairs[:-2]


def test_dataset_shapes_and_mask_range(pairs):
    imgs, masks = zip(*pairs)
    ds = NerveDataset(imgs, masks, get_val_transform())
    img, mask = ds[0]
    assert img.shape == (3, IMG_SIZE, IMG_SIZE) and mask.shape == (1, IMG_SIZE, IMG_SIZE)
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}


def test_train_transform_seed_is_reproducible(pairs):
    imgs, masks = zip(*pairs)
    a = NerveDataset(imgs, masks, get_train_transform(seed=7))[0][0]
    b = NerveDataset(imgs, masks, get_train_transform(seed=7))[0][0]
    assert torch.equal(a, b)


def test_set_seed_reproducible():
    train.set_seed(1)
    a = torch.rand(3)
    train.set_seed(1)
    assert torch.equal(a, torch.rand(3))


# --- train loop ---
def test_train_and_eval_one_epoch(pairs):
    imgs, masks = zip(*pairs)
    loader = DataLoader(NerveDataset(imgs, masks, get_val_transform()), batch_size=4, num_workers=0)
    model, loss_fn = TinyNet(), DiceBCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    l0 = train.train_one_epoch(model, loader, opt, loss_fn, "cpu")
    for _ in range(5):
        l1 = train.train_one_epoch(model, loader, opt, loss_fn, "cpu")
    assert np.isfinite(l0) and l1 < l0
    assert 0.0 <= train.evaluate(model, loader, "cpu") <= 1.0


def test_build_model_forward(monkeypatch):
    real = train.smp.Unet
    monkeypatch.setattr(train.smp, "Unet", lambda **kw: real(**{**kw, "encoder_weights": None}))  # no download
    model = train.build_model().eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape == (1, 1, IMG_SIZE, IMG_SIZE)


# --- predict / TTA ---
@pytest.mark.parametrize("fn", [
    predict.predict_tta,
    predict.predict_tta_elastic,
    predict.predict_tta_crop,
    predict.predict_tta_multiscale,
])
def test_tta_outputs_probabilities_same_size(fn):
    torch.manual_seed(0)
    model = TinyNet().eval()
    out = fn(model, torch.randn(3, IMG_SIZE, IMG_SIZE), "cpu")
    assert out.shape[-2:] == (IMG_SIZE, IMG_SIZE)
    assert torch.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


def test_evaluate_tta_returns_dice(pairs):
    imgs, masks = zip(*pairs)
    ds = NerveDataset(imgs, masks, get_val_transform())
    d = predict.evaluate_tta(TinyNet().eval(), ds, "cpu")
    assert 0.0 <= d <= 1.0
