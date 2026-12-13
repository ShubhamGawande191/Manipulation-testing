"""Image-space augmentations for visual sim2real (camera images, uint8 RGB, H x W x 3).

Which one to use:
- Training a LeRobot policy (ACT, diffusion, SmolVLA, ...): use LeRobot's own GPU transforms with
  the robot preset in ``config/augment/lerobot_robot.json`` (``--dataset.image_transforms.*``,
  ``backend=gpu``). It covers color jitter, gamma, color temperature, band shadows, Gaussian
  light patches, motion/Gaussian blur, noise, JPEG, coarse dropout and affine jitter.
- This module: everything else (our own RL loops, sim data generation, offline augmentation) and
  the effects LeRobot does not have: polygon cast shadows (darkening only), specular glare,
  vignetting, illumination gradients, defocus, shot and salt-and-pepper noise, low-res sensors.

The same pipeline runs on simulator renders (to cover what the twin does not render: real shadows,
sensor noise, glare, blur) and on real frames (to cover lighting the recordings did not see). It is
deliberately plain numpy + OpenCV so it runs in the training loop, in data generation and on Colab.

Groups (each op takes ``(img, rng)`` and returns a new uint8 image of the same shape):

- photometric: brightness/contrast, gamma, saturation, hue, white balance (per-channel gain)
- lighting: random soft shadows (polygon), light patches (soft bright/colored spots), illumination
  gradient, vignetting, specular glare
- blur: Gaussian blur, motion blur (camera shake while the arm moves), defocus
- sensor: Gaussian read noise, shot noise, salt-and-pepper, JPEG artifacts, downscale-upscale
- occlusion: cutout (random erasing) patches
- geometry: random shift with edge padding (DrQ-style), small rotation

``Augment(preset)`` composes them; ``PRESETS`` holds "light", "medium" and "strong". Everything is
seeded through ``numpy.random.Generator`` so a run is reproducible (``Augment(...)(img, seed=k)``).
Apply the same draw to all cameras of one timestep with ``Augment.apply_many``; draw per frame
for video only if the policy should see flicker.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

Op = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def _soft_mask(h: int, w: int, draw: Callable[[np.ndarray], None], soften: float) -> np.ndarray:
    """Float mask in [0, 1] from a drawing callback, blurred by ``soften`` x min(h, w)."""
    m = np.zeros((h, w), np.float32)
    draw(m)
    k = int(soften * min(h, w)) | 1
    if k > 1:
        m = cv2.GaussianBlur(m, (k, k), 0)
    return np.clip(m, 0.0, 1.0)


# ---------------------------------------------------------------- photometric
def brightness_contrast(img, rng, b=(-0.25, 0.25), c=(0.7, 1.3)):
    x = img.astype(np.float32)
    mean = x.mean()
    return _u8((x - mean) * rng.uniform(*c) + mean + rng.uniform(*b) * 255)


def gamma(img, rng, g=(0.7, 1.5)):
    lut = (np.linspace(0, 1, 256) ** rng.uniform(*g) * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def saturation(img, rng, s=(0.5, 1.5)):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(*s)
    return cv2.cvtColor(_u8(hsv), cv2.COLOR_HSV2RGB)


def hue(img, rng, deg=(-12, 12)):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = (hsv[..., 0].astype(np.int16) + int(rng.uniform(*deg) / 2)) % 180  # OpenCV hue is 0..179
    hsv[..., 0] = h.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def white_balance(img, rng, gain=(0.8, 1.2)):
    return _u8(img.astype(np.float32) * rng.uniform(*gain, size=3))


# ---------------------------------------------------------------- lighting
def random_shadow(img, rng, n=(1, 3), dark=(0.35, 0.75), soften=0.08):
    """Soft polygon shadows (arm, operator, objects between the lamp and the table)."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for _ in range(int(rng.integers(n[0], n[1] + 1))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.15, 0.5) * min(h, w)
        ang = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(3, 7))))
        rad = r * rng.uniform(0.5, 1.0, ang.size)
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
        mask = _soft_mask(h, w, lambda m, p=pts: cv2.fillPoly(m, [p], 1.0), soften)
        out *= 1.0 - mask[..., None] * (1.0 - rng.uniform(*dark))
    return _u8(out)


def light_patch(img, rng, n=(1, 2), gain=(0.15, 0.5), colored=0.5, soften=0.15):
    """Soft bright spots, optionally tinted (lamp hotspots, sun through a window, LED spill)."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for _ in range(int(rng.integers(n[0], n[1] + 1))):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        ax = (int(rng.uniform(0.08, 0.35) * w), int(rng.uniform(0.08, 0.35) * h))
        mask = _soft_mask(
            h, w, lambda m: cv2.ellipse(m, c, ax, rng.uniform(0, 180), 0, 360, 1.0, -1), soften
        )
        tint = rng.uniform(0.6, 1.0, 3) if rng.random() < colored else np.ones(3)
        out += mask[..., None] * rng.uniform(*gain) * 255 * tint
    return _u8(out)


def illumination_gradient(img, rng, strength=(0.15, 0.45)):
    """Linear falloff across the image (one-sided window light)."""
    h, w = img.shape[:2]
    a = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (xx / w - 0.5) * np.cos(a) + (yy / h - 0.5) * np.sin(a)
    g = 1.0 + rng.uniform(*strength) * g / max(np.abs(g).max(), 1e-6)
    return _u8(img.astype(np.float32) * g[..., None])


def vignette(img, rng, strength=(0.2, 0.6)):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / np.sqrt(2)
    return _u8(img.astype(np.float32) * (1.0 - rng.uniform(*strength) * r**2)[..., None])


def glare(img, rng, size=(0.03, 0.12)):
    """Small saturated specular highlight (shiny tray, keyboard, gripper)."""
    h, w = img.shape[:2]
    c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
    r = max(2, int(rng.uniform(*size) * min(h, w)))
    mask = _soft_mask(h, w, lambda m: cv2.circle(m, c, r, 1.0, -1), 0.03)
    return _u8(img.astype(np.float32) * (1 - mask[..., None]) + 255 * mask[..., None])


# ---------------------------------------------------------------- blur
def gaussian_blur(img, rng, sigma=(0.3, 2.0)):
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(*sigma))


def motion_blur(img, rng, length=(3, 11)):
    k = int(rng.integers(length[0], length[1] + 1)) | 1
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0 / k
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
    kern = cv2.warpAffine(kern, rot, (k, k))
    return cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))


def defocus(img, rng, radius=(1, 4)):
    r = int(rng.integers(radius[0], radius[1] + 1))
    kern = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(kern, (r, r), r, 1.0, -1)
    return cv2.filter2D(img, -1, kern / kern.sum())


# ---------------------------------------------------------------- sensor
def gaussian_noise(img, rng, sigma=(2.0, 12.0)):
    return _u8(img.astype(np.float32) + rng.normal(0, rng.uniform(*sigma), img.shape))


def shot_noise(img, rng, photons=(20.0, 120.0)):
    lam = rng.uniform(*photons)
    return _u8(rng.poisson(img.astype(np.float32) / 255 * lam) / lam * 255)


def salt_pepper(img, rng, amount=(0.001, 0.01)):
    out = img.copy()
    m = rng.random(img.shape[:2])
    a = rng.uniform(*amount)
    out[m < a / 2] = 0
    out[m > 1 - a / 2] = 255
    return out


def jpeg(img, rng, quality=(20, 70)):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(*quality))])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if ok else img


def downscale(img, rng, factor=(0.3, 0.7)):
    h, w = img.shape[:2]
    f = rng.uniform(*factor)
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- occlusion / geometry
def cutout(img, rng, n=(1, 3), size=(0.05, 0.2)):
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(int(rng.integers(n[0], n[1] + 1))):
        ph, pw = int(rng.uniform(*size) * h), int(rng.uniform(*size) * w)
        y, x = int(rng.integers(0, max(1, h - ph))), int(rng.integers(0, max(1, w - pw)))
        out[y : y + ph, x : x + pw] = rng.integers(0, 256, 3, dtype=np.uint8)
    return out


def shift(img, rng, pad=4):
    """DrQ random shift: pad by replicating the border, crop back at a random offset."""
    h, w = img.shape[:2]
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    y, x = rng.integers(0, 2 * pad + 1, 2)
    return np.ascontiguousarray(p[y : y + h, x : x + w])


def rotate(img, rng, deg=(-3.0, 3.0)):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(*deg), 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


OPS: dict[str, Op] = {
    f.__name__: f
    for f in (
        brightness_contrast, gamma, saturation, hue, white_balance,
        random_shadow, light_patch, illumination_gradient, vignette, glare,
        gaussian_blur, motion_blur, defocus,
        gaussian_noise, shot_noise, salt_pepper, jpeg, downscale,
        cutout, shift, rotate,
    )
}  # fmt: skip


@dataclass(frozen=True)
class Step:
    op: str
    p: float  # probability the op is applied


PRESETS: dict[str, tuple[Step, ...]] = {
    "light": (
        Step("brightness_contrast", 0.5), Step("white_balance", 0.3), Step("gaussian_noise", 0.3),
        Step("shift", 0.5),
    ),
    "medium": (
        Step("brightness_contrast", 0.8), Step("gamma", 0.3), Step("saturation", 0.3),
        Step("hue", 0.2), Step("white_balance", 0.5), Step("random_shadow", 0.4),
        Step("light_patch", 0.2), Step("illumination_gradient", 0.3), Step("gaussian_blur", 0.2),
        Step("motion_blur", 0.2), Step("gaussian_noise", 0.4), Step("jpeg", 0.3),
        Step("shift", 0.8),
    ),
    "strong": tuple(Step(name, 0.35) for name in OPS) + (Step("shift", 0.9),),
}  # fmt: skip


@dataclass
class Augment:
    """Apply a preset (or an explicit list of steps) in a fixed order, each with its probability."""

    preset: str | Sequence[Step] = "medium"
    steps: tuple[Step, ...] = field(init=False)

    def __post_init__(self) -> None:
        steps = PRESETS[self.preset] if isinstance(self.preset, str) else tuple(self.preset)
        unknown = [s.op for s in steps if s.op not in OPS]
        if unknown:
            raise ValueError(f"unknown augmentation(s): {unknown}")
        self.steps = steps

    def plan(self, rng: np.random.Generator) -> list[tuple[str, int]]:
        """Which ops fire, with a sub-seed each, so several cameras can share one draw."""
        return [(s.op, int(rng.integers(2**31))) for s in self.steps if rng.random() < s.p]

    @staticmethod
    def run(img: np.ndarray, plan: list[tuple[str, int]]) -> np.ndarray:
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected uint8 HxWx3, got {img.dtype} {img.shape}")
        for op, seed in plan:
            img = OPS[op](img, np.random.default_rng(seed))
        return img

    def __call__(self, img: np.ndarray, seed: int | None = None, rng=None) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng(seed)
        return self.run(img, self.plan(rng))

    def apply_many(self, imgs: Sequence[np.ndarray], seed: int | None = None, rng=None):
        """Same ops for every camera of one timestep (lighting is shared by the scene)."""
        rng = rng if rng is not None else np.random.default_rng(seed)
        plan = self.plan(rng)
        return [self.run(im, plan) for im in imgs]
