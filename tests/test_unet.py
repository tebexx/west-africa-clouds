"""U-Net, its loss and its patch data, on tiny CPU examples."""

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from bora.datasets.patches import IGNORE, Normalizer, PatchDataset, SplitImages, labels_to_uint8
from bora.datasets.seg import PixelSample
from bora.models.unet import UNet, masked_bce, predict_proba


def test_unet_shapes_and_any_image_size():
    model = UNet(in_channels=5, base_channels=4, depth=3)
    assert model(torch.zeros(2, 5, 64, 64)).shape == (2, 64, 64)
    p = predict_proba(model, torch.zeros(3, 5, 47, 61), batch_size=2)  # not multiples of 8
    assert p.shape == (3, 47, 61) and ((p >= 0) & (p <= 1)).all()


def test_masked_bce_ignores_unlabelled_pixels():
    logits = torch.tensor([[10.0, -10.0, 0.0]])
    labels = torch.tensor([[1, 0, IGNORE]], dtype=torch.uint8)
    assert float(masked_bce(logits, labels)) < 1e-3  # the ignored pixel (logit 0) adds nothing
    all_ignored = torch.full((1, 3), IGNORE, dtype=torch.uint8)
    assert float(masked_bce(logits, all_ignored)) == 0.0


def test_normalizer_and_labels():
    X = np.array([[1.0, 10.0], [3.0, 10.0]], np.float32)
    norm = Normalizer.fit(PixelSample(X, np.zeros(2), np.zeros(2), np.zeros(2), ["a", "b"]))
    assert np.allclose(norm.mean, [2, 10]) and np.allclose(norm.std, [1, 1])  # zero std -> 1
    img = np.array([[[3.0]], [[np.nan]]], np.float32)  # (feature, y, x)
    assert np.allclose(norm.apply(img).ravel(), [1.0, 0.0])  # NaN -> 0 = training mean
    back = Normalizer.from_dict(norm.to_dict())
    assert np.array_equal(back.mean, norm.mean) and np.array_equal(back.std, norm.std)
    assert list(labels_to_uint8(np.array([1.0, 0.0, np.nan]))) == [1, 0, IGNORE]


def test_patches_keep_features_and_labels_aligned_under_augmentation():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=(3, 20, 24)).astype(np.uint8)
    # feature 0 is a copy of the label: any misaligned flip/rotation would break equality
    features = np.stack([labels, rng.integers(0, 9, labels.shape)], axis=1).astype(np.float16)
    images = SplitImages(features, labels, np.zeros_like(labels), np.arange(3))
    data = PatchDataset(images, patch_size=8, length=50, augment=True, seed=1)
    for i in range(len(data)):
        x, y = data[i]
        assert x.shape == (2, 8, 8) and y.shape == (8, 8)
        assert np.array_equal(x[0], y)


def test_unet_can_learn_a_simple_rule():
    # cloudy where feature 0 > 0: a few steps must reduce the loss a lot
    torch.manual_seed(0)
    x = torch.randn(8, 3, 16, 16)
    y = (x[:, 0] > 0).to(torch.uint8)
    model = UNet(3, base_channels=8, depth=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = masked_bce(model(x), y)
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss)
    assert float(loss) < 0.3 * first
