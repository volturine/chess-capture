"""Shared geometry, candidate detection and patch sampling.

The candidate detector and the patch sampler must match the browser implementation in
src/lib/lattice.ts and src/lib/xcorner.ts exactly, so the network sees at inference what it
saw in training.
"""
from __future__ import annotations

import cv2
import numpy as np

PATCH = 21
SCALES = (16.0, 26.0, 42.0)  # window sizes in pixels at 640-px frame width; cover cells of 10..70 px


def homography(quad: np.ndarray) -> np.ndarray:
    """Map unit-square board coordinates (u, v) in [0, 1] to image pixels; quad is a1, h1, h8, a8."""
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    return cv2.getPerspectiveTransform(src, np.float32(quad))


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
    return p[:, :2] / p[:, 2:3]


def lattice_points(H: np.ndarray, lo: int = 0, hi: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """All integer grid points i, j in [lo, hi] and their image positions."""
    ij = np.array([(i, j) for i in range(lo, hi + 1) for j in range(lo, hi + 1)], dtype=np.float64)
    return ij, project(H, ij / 8.0)


def cell_size(H: np.ndarray, ij: np.ndarray) -> np.ndarray:
    """Local cell size in pixels at each grid point (geometric mean of the two steps)."""
    a = project(H, ij / 8.0)
    u = project(H, (ij + [1, 0]) / 8.0)
    v = project(H, (ij + [0, 1]) / 8.0)
    return np.sqrt(np.linalg.norm(u - a, axis=1) * np.linalg.norm(v - a, axis=1))


def response(gray: np.ndarray) -> np.ndarray:
    """Saddle response: positive Hessian determinant magnitude (matches lattice.ts)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    ixx = cv2.Sobel(blur, cv2.CV_32F, 2, 0, ksize=3)
    iyy = cv2.Sobel(blur, cv2.CV_32F, 0, 2, ksize=3)
    ixy = cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=3)
    r = ixy * ixy - ixx * iyy
    r[r < 0] = 0
    return r


def candidates(gray: np.ndarray, limit: int = 1000, floor: float = 0.003, radius: int = 3) -> np.ndarray:
    """Local maxima of the saddle response, strongest first (matches lattice.ts)."""
    r = response(gray)
    m = r.max()
    if m <= 0:
        return np.zeros((0, 2))
    dil = cv2.dilate(r, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    peak = (r >= dil) & (r >= m * floor)
    margin = radius + 4
    peak[:margin] = False
    peak[-margin:] = False
    peak[:, :margin] = False
    peak[:, -margin:] = False
    ys, xs = np.nonzero(peak)
    order = np.argsort(-r[ys, xs])[:limit]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float64)


def patch(gray: np.ndarray, x: float, y: float, window: float, angle: float = 0.0, flip: bool = False) -> np.ndarray:
    """21×21 bilinear sample of a window centred on (x, y), contrast-normalised (matches xcorner.ts)."""
    step = window / PATCH
    k = (np.arange(PATCH) - (PATCH - 1) / 2) * step
    gx, gy = np.meshgrid(k, k)
    if flip:
        gx = -gx
    if angle:
        c, s = np.cos(angle), np.sin(angle)
        gx, gy = gx * c - gy * s, gx * s + gy * c
    mx = (gx + x).astype(np.float32)
    my = (gy + y).astype(np.float32)
    out = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out -= out.mean()
    out /= out.std() + 4.0
    return out
