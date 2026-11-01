"""Labelled patches from real photos whose board quads are known."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from common import SCALES, candidates, cell_size, homography, lattice_points, patch

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / 'test' / 'fixtures'


def boards() -> dict[str, np.ndarray]:
    """Fixture name -> verified quad (a1, h1, h8, a8) at 640-px width."""
    out: dict[str, np.ndarray] = {}
    for name, quad in json.loads((FIX / 'angles.truth.json').read_text()).items():
        out[f'{name}-640'] = np.array(quad, dtype=np.float64)
    out['board-far-640'] = np.array([[481, 272], [447, 77], [226, 80], [204, 276]], dtype=np.float64)
    out['board-side-640'] = np.array(json.loads((FIX / 'board-side-640.truth.json').read_text())['corners'], dtype=np.float64)
    return out


def load(name: str) -> np.ndarray:
    dims = json.loads((FIX / f'{name}.json').read_text())
    raw = np.fromfile(FIX / f'{name}.gray', dtype=np.uint8)
    return raw.reshape(dims['height'], dims['width'])


def snap(r: np.ndarray, p: np.ndarray, reach: float) -> np.ndarray | None:
    """Move p to the strongest response peak within `reach` px, or None if there is none."""
    x, y = int(round(p[0])), int(round(p[1]))
    R = max(2, int(round(reach)))
    h, w = r.shape
    x0, x1, y0, y1 = max(0, x - R), min(w, x + R + 1), max(0, y - R), min(h, y + R + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    win = r[y0:y1, x0:x1]
    if win.max() <= r.max() * 0.004:
        return None
    yy, xx = np.unravel_index(np.argmax(win), win.shape)
    return np.array([x0 + xx, y0 + yy], dtype=np.float64)


def samples(name: str, quad: np.ndarray, rng: np.random.Generator, augment: int) -> tuple[list[np.ndarray], list[int]]:
    from common import response

    gray = load(name)
    r = response(gray)
    H = homography(quad)
    ij, pts = lattice_points(H)
    cells = cell_size(H, ij)
    inner = (ij[:, 0] >= 1) & (ij[:, 0] <= 7) & (ij[:, 1] >= 1) & (ij[:, 1] <= 7)
    X: list[np.ndarray] = []
    Y: list[int] = []
    positives: list[tuple[np.ndarray, float]] = []
    snapped: list[tuple[np.ndarray, float, float]] = []
    for k in np.nonzero(inner)[0]:
        q = snap(r, pts[k], cells[k] * 0.15)
        if q is not None and np.linalg.norm(q - pts[k]) < cells[k] * 0.2:
            snapped.append((q, cells[k], float(r[int(q[1]), int(q[0])])))
    if snapped:
        typical = float(np.median([v for _, _, v in snapped]))
        # Corners hidden by a piece snap to a weak piece feature; leave those out.
        positives = [(q, c) for q, c, v in snapped if v >= typical * 0.2]
    for q, c in positives:
        for _ in range(augment):
            w = float(np.clip(c * rng.uniform(0.6, 1.6), 12, 64))
            j = rng.normal(0, 0.6, 2)
            X.append(patch(gray, q[0] + j[0], q[1] + j[1], w, rng.uniform(0, 2 * np.pi), bool(rng.integers(2))))
            Y.append(1)
    # Hard negatives: the board's own border junctions and outer corners, cell centres and edge midpoints.
    hard: list[tuple[np.ndarray, float]] = []
    border = ~inner
    for k in np.nonzero(border)[0]:
        hard.append((pts[k], cells[k]))
    half = np.array([(i + 0.5, j + 0.5) for i in range(8) for j in range(8)] + [(i + 0.5, j) for i in range(8) for j in range(1, 8)] + [(i, j + 0.5) for i in range(1, 8) for j in range(8)])
    hp = project(H, half / 8.0) if False else None
    from common import project as proj

    hp = proj(H, half / 8.0)
    hc = cell_size(H, np.floor(half))
    for p, c in zip(hp, hc):
        hard.append((p, c))
    # Clutter negatives: response peaks away from every inner corner.
    cand = candidates(gray)
    inner_pts = pts[inner]
    inner_cells = cells[inner]
    for p in cand:
        d = np.linalg.norm(inner_pts - p, axis=1)
        k = int(np.argmin(d))
        if d[k] < inner_cells[k] * 0.35:
            continue  # near a real corner: ambiguous (may be occluded), leave out
        hard.append((p, None))
    for p, c in hard:
        reps = max(1, augment // 3)
        for _ in range(reps):
            w = float(rng.choice(SCALES) * rng.uniform(0.85, 1.15)) if c is None else float(np.clip(c * rng.uniform(0.5, 1.8), 12, 64))
            X.append(patch(gray, p[0] + rng.normal(0, 0.6), p[1] + rng.normal(0, 0.6), w, rng.uniform(0, 2 * np.pi), bool(rng.integers(2))))
            Y.append(0)
    return X, Y


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for name, quad in boards().items():
        X, Y = samples(name, quad, rng, 4)
        print(name, 'patches', len(X), 'positives', sum(Y))
