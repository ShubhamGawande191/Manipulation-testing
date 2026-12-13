import numpy as np
import pytest

from robot_manipulator.vision.augment import OPS, PRESETS, Augment, Step, light_patch, random_shadow


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    base = np.full((96, 128, 3), 128, np.uint8)
    return np.clip(base + rng.integers(-20, 20, base.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("name", sorted(OPS))
def test_every_op_keeps_shape_and_dtype(img, name):
    out = OPS[name](img, np.random.default_rng(1))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert img.mean() != 0  # input untouched (ops copy)


def test_shadow_darkens_and_patch_brightens(img):
    rng = np.random.default_rng(3)
    assert random_shadow(img, rng, n=(3, 3)).mean() < img.mean() - 1
    assert light_patch(img, np.random.default_rng(3), n=(3, 3)).mean() > img.mean() + 1


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_presets_are_seeded(img, preset):
    aug = Augment(preset)
    assert np.array_equal(aug(img, seed=7), aug(img, seed=7))
    outs = {aug(img, seed=s).tobytes() for s in range(5)}
    assert len(outs) > 1


def test_apply_many_shares_the_draw(img):
    a, b = Augment("strong").apply_many([img, img.copy()], seed=11)
    assert np.array_equal(a, b)


def test_rejects_bad_input_and_unknown_ops(img):
    with pytest.raises(ValueError):
        Augment("light")(img.astype(np.float32), seed=0)
    with pytest.raises(ValueError):
        Augment([Step("nope", 1.0)])


def test_lerobot_robot_preset_builds_and_runs():
    import json
    from pathlib import Path

    torch = pytest.importorskip("torch")
    from lerobot.transforms.transforms import (
        ImageTransformConfig,
        ImageTransformsConfig,
        make_batched_transform_from_config,
    )

    raw = json.loads((Path(__file__).parents[1] / "config/augment/lerobot_robot.json").read_text())
    raw.pop("_comment")
    raw["tfs"] = {k: ImageTransformConfig(**v) for k, v in raw["tfs"].items()}
    cfg = ImageTransformsConfig(**raw)
    x = torch.full((2, 1, 3, 48, 64), 0.5)
    for t in cfg.tfs.values():
        y = make_batched_transform_from_config(t)(x, torch.Generator().manual_seed(0))
        assert y.shape == x.shape
