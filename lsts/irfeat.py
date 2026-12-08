"""Handcrafted IR channels as in the original MMDG code (OMGGGGG/mmdg, models/regrad.py: the IR input is
cat(IR, HOG(IR), PLGF(IR)) along channels).  MMDG's dataloader that computes them is not released, so both are
re-implemented here with standard definitions (numpy / scipy only):

  HOG  : skimage-style HOG visualisation image - 9 unsigned orientation bins per 8x8 cell (no block
         normalisation, as skimage draws `hog_image` from the raw cell histograms); each cell is drawn as a sum of
         bin-weighted line segments along the edge direction.
  PLGF : pattern of local gravitational force (Bhattacharjee & Roy, 2010):
         arctan( sqrt( (I * Mx / I)^2 + (I * My / I)^2 ) ),  Mx(x, y) = x / (x^2 + y^2)^1.5 on a 5x5 window.

`ir_hog_plgf(gray)` takes an HxW float image in [0, 1] and returns HxWx3 uint8 (IR, HOG, PLGF), each channel
min-max scaled to [0, 255].
"""
import numpy as np
from scipy.ndimage import convolve

_CELL, _BINS = 8, 9


def _line_templates(cell=_CELL, bins=_BINS):
    """[bins, cell, cell] anti-aliased line segments through the cell centre along the edge direction of each bin."""
    c = (cell - 1) / 2.0
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
    t = []
    for b in range(bins):
        grad_dir = np.pi * (b + 0.5) / bins          # gradient orientation of the bin (unsigned, 0..pi)
        ex, ey = -np.sin(grad_dir), np.cos(grad_dir)  # edge direction = perpendicular to the gradient
        dist = np.abs((xx - c) * ey - (yy - c) * ex)  # distance to the line through the centre
        along = np.abs((xx - c) * ex + (yy - c) * ey)
        t.append(np.clip(1.0 - dist, 0, 1) * (along <= c + 0.5))
    return np.stack(t).astype(np.float32)


_TEMPLATES = _line_templates()


def hog_image(img, cell=_CELL, bins=_BINS):
    img = img.astype(np.float32)
    gy, gx = np.zeros_like(img), np.zeros_like(img)
    gy[1:-1] = img[2:] - img[:-2]
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    b = np.minimum((ang / np.pi * bins).astype(np.int64), bins - 1)
    H, W = img.shape
    hc, wc = H // cell, W // cell
    mag, b = mag[:hc * cell, :wc * cell], b[:hc * cell, :wc * cell]
    onehot = np.zeros((hc * cell, wc * cell, bins), np.float32)
    np.put_along_axis(onehot, b[..., None], mag[..., None], axis=-1)
    hist = onehot.reshape(hc, cell, wc, cell, bins).sum((1, 3))           # [hc, wc, bins]
    cells = np.einsum("ijb,bpq->ipjq", hist, _TEMPLATES).reshape(hc * cell, wc * cell)
    out = np.zeros_like(img)
    out[:hc * cell, :wc * cell] = cells
    return out


def _plgf_masks(size=5):
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    d3 = (x ** 2 + y ** 2) ** 1.5
    d3[r, r] = 1.0
    mx, my = x / d3, y / d3
    mx[r, r] = my[r, r] = 0.0
    return mx, my


_MX, _MY = _plgf_masks()


def plgf_image(img, eps=1e-3):
    img = img.astype(np.float32) + eps
    fx = convolve(img, _MX, mode="reflect") / img
    fy = convolve(img, _MY, mode="reflect") / img
    return np.arctan(np.sqrt(fx ** 2 + fy ** 2))


def _to_u8(a):
    lo, hi = float(a.min()), float(a.max())
    return np.zeros(a.shape, np.uint8) if hi - lo < 1e-8 else ((a - lo) / (hi - lo) * 255).round().astype(np.uint8)


def ir_hog_plgf(gray):
    """gray: HxW float in [0, 1] -> HxWx3 uint8 (IR, HOG(IR), PLGF(IR))."""
    return np.stack([_to_u8(gray), _to_u8(hog_image(gray)), _to_u8(plgf_image(gray))], axis=-1)
