"""Synthetic chessboard scenes with exact corner labels.

Boards are rendered flat (wood grain, random palettes, frames, hinge lines), warped with a
random perspective onto backgrounds taken from real photos (their real boards blurred out),
then pieces, hands, lighting, blur, noise and JPEG artefacts are added.
"""
from __future__ import annotations

import cv2
import numpy as np

from common import SCALES, candidates, cell_size, homography, lattice_points, patch, project
from real import boards, load

W, H = 640, 480
LIGHT = [(222, 196, 160), (238, 226, 200), (240, 240, 235), (235, 236, 208), (205, 210, 215), (250, 230, 190)]
DARK = [(140, 86, 52), (110, 62, 38), (120, 150, 86), (60, 60, 60), (75, 105, 150), (170, 100, 60), (90, 50, 30)]
FRAME = [(100, 55, 32), (70, 40, 25), (160, 110, 70), (40, 40, 40), (200, 170, 130), (130, 30, 30)]


def backgrounds(rng: np.random.Generator) -> list[np.ndarray]:
    """Real photos with their real boards smeared out, so they hold no unlabelled corners."""
    out = []
    for name, quad in boards().items():
        g = load(name).astype(np.float32)
        c = quad.mean(axis=0)
        grown = (c + (quad - c) * 1.35).astype(np.int32)
        mask = np.zeros(g.shape, np.uint8)
        cv2.fillConvexPoly(mask, grown, 255)
        smear = cv2.GaussianBlur(g, (0, 0), 25)
        g = np.where(mask > 0, smear, g)
        out.append(cv2.resize(g, (W, H)))
    return out


def wood(n: int, rng: np.random.Generator, vertical: bool) -> np.ndarray:
    """Grain texture in [0.85, 1.15]: noise stretched along one axis."""
    t = rng.normal(0, 1, (n // 8 + 2, n)).astype(np.float32)
    t = cv2.resize(t, (n, n), interpolation=cv2.INTER_CUBIC)
    t = cv2.GaussianBlur(t, (0, 0), 1.0)
    t = 1 + 0.06 * rng.uniform(0.3, 1.5) * t
    return t.T if vertical else t


def flat_board(rng: np.random.Generator, S: int) -> tuple[np.ndarray, float]:
    """Board image of size S×S (gray, float) and frame width in cells."""
    cell = S / (8 + 2 * 1.2)
    frame = rng.uniform(0, 1.2) if rng.random() < 0.85 else 0.0
    off = (S - 8 * cell) / 2
    light = np.array(LIGHT[rng.integers(len(LIGHT))], np.float32) * rng.uniform(0.85, 1.1)
    dark = np.array(DARK[rng.integers(len(DARK))], np.float32) * rng.uniform(0.8, 1.15)
    fcol = np.array(FRAME[rng.integers(len(FRAME))], np.float32) * rng.uniform(0.8, 1.15)
    img = np.zeros((S, S, 3), np.float32)
    img[:] = rng.uniform(40, 200)  # outside the frame: replaced by the background later
    f0 = off - frame * cell
    img[int(f0):int(S - f0), int(f0):int(S - f0)] = fcol
    grainA = wood(S, rng, False)
    grainB = wood(S, rng, True)
    for r in range(8):
        for c in range(8):
            y0, y1 = int(off + r * cell), int(off + (r + 1) * cell)
            x0, x1 = int(off + c * cell), int(off + (c + 1) * cell)
            col = light if (r + c) % 2 == 0 else dark
            grain = grainA if rng.random() < 0.5 else grainB
            img[y0:y1, x0:x1] = col * grain[y0:y1, x0:x1, None]
    if rng.random() < 0.4:  # inlay line around the squares
        cv2.rectangle(img, (int(off - 2), int(off - 2)), (int(S - off + 1), int(S - off + 1)), (20, 20, 20), 1)
    if rng.random() < 0.4:  # folding hinge across the middle
        cv2.line(img, (int(f0), S // 2), (int(S - f0), S // 2), (30, 20, 15), max(1, int(cell * 0.04)))
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g, frame


def scene(rng: np.random.Generator, bgs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (gray image, quad of the 8×8 squares, occlusion mask)."""
    S = 512
    board, frame = flat_board(rng, S)
    cell = S / (8 + 2 * 1.2)
    off = (S - 8 * cell) / 2
    margin = frame * cell
    # Destination: random perspective of the square region; cell size 9..60 px.
    size = rng.uniform(80, 460)
    cx, cy = rng.uniform(0.15 * W, 0.85 * W), rng.uniform(0.2 * H, 0.8 * H)
    tilt = rng.uniform(0, 1.1)  # radians away from straight down
    rot = rng.uniform(0, 2 * np.pi)
    base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64) * size / 2
    base[:, 1] *= np.cos(tilt)
    # Far edge shrinks with tilt (perspective): squeeze the top.
    squeeze = 1 - rng.uniform(0.0, 0.45) * np.sin(tilt)
    base[:2, 0] *= squeeze
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    dst = base @ R.T + [cx, cy]
    # Map the board's square region (not the frame) to dst.
    srcq = np.float32([[off, off], [S - off, off], [S - off, S - off], [off, S - off]])
    M = cv2.getPerspectiveTransform(srcq, np.float32(dst))
    bg = bgs[rng.integers(len(bgs))].copy()
    if rng.random() < 0.5:
        bg = bg[:, ::-1].copy()
    bg = bg * rng.uniform(0.6, 1.3) + rng.uniform(-30, 30)
    warped = cv2.warpPerspective(board, M, (W, H), flags=cv2.INTER_LINEAR)
    region = np.float32([[off - margin, off - margin], [S - off + margin, off - margin], [S - off + margin, S - off + margin], [off - margin, S - off + margin]])
    rmask = cv2.warpPerspective(np.ones((S, S), np.float32), M, (W, H))
    fm = np.zeros((S, S), np.float32)
    cv2.fillConvexPoly(fm, region.astype(np.int32), 1.0)
    fmask = cv2.warpPerspective(fm, M, (W, H))
    img = bg * (1 - fmask) + warped * fmask
    quad = cv2.perspectiveTransform(srcq[None], M)[0].astype(np.float64)
    # Pieces: silhouettes standing "up" in the image, on random squares.
    occ = np.zeros((H, W), np.float32)
    Hq = homography(quad)
    up = np.array([0.0, -1.0])
    mode = rng.random()
    if mode < 0.45:
        # Starting position: the two outer ranks on each side are full.
        filled = np.zeros((8, 8), bool)
        filled[[0, 1, 6, 7], :] = True
        if rng.random() < 0.5:
            filled = filled.T
        filled &= rng.random((8, 8)) > 0.05
    elif mode < 0.8:
        # Mid-game: sparser, biased towards the home ranks.
        weight = np.array([0.6, 0.5, 0.3, 0.2, 0.2, 0.3, 0.5, 0.6])[:, None] * np.ones((1, 8))
        filled = rng.random((8, 8)) < weight * rng.uniform(0.5, 1.2)
        if rng.random() < 0.5:
            filled = filled.T
    else:
        filled = rng.random((8, 8)) < rng.uniform(0.0, 0.5)
    for r in range(8):
        for c in range(8):
            if not filled[r, c]:
                continue
            centre = project(Hq, np.array([[(c + 0.5) / 8, (r + 0.5) / 8]]))[0]
            here = cell_size(Hq, np.array([[c, r]], np.float64))[0]
            w = here * rng.uniform(0.45, 0.75)
            h = here * rng.uniform(0.8, 3.2) * (0.3 + np.sin(tilt))
            tone = rng.uniform(200, 245) if rng.random() < 0.5 else rng.uniform(20, 80)
            top = centre + up * h
            pts = np.array([centre + [-w / 2, 0], centre + [w / 2, 0], top + [w * 0.25, 0], top + [-w * 0.25, 0]], np.int32)
            col = float(tone)
            layer = np.zeros((H, W), np.float32)
            cv2.fillConvexPoly(layer, pts, 1.0, lineType=cv2.LINE_AA)
            cv2.ellipse(layer, tuple(int(v) for v in centre), (max(1, int(w / 2)), max(1, int(w / 4))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
            cv2.circle(layer, tuple(int(v) for v in top), max(1, int(w * 0.3)), 1.0, -1, cv2.LINE_AA)
            shade = col * (0.75 + 0.5 * np.linspace(0, 1, W)[None, :] * rng.uniform(0.2, 1))
            img = img * (1 - layer) + shade * layer
            occ = np.maximum(occ, layer)
    if rng.random() < 0.15:  # a hand
        centre = rng.uniform([0, 0], [W, H])
        axes = (int(rng.uniform(30, 90)), int(rng.uniform(20, 50)))
        layer = np.zeros((H, W), np.float32)
        cv2.ellipse(layer, tuple(int(v) for v in centre), axes, rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
        img = img * (1 - layer) + rng.uniform(120, 200) * layer
        occ = np.maximum(occ, layer)
    # Lighting gradient, glare, blur, noise, JPEG.
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    img = img * (1 + rng.uniform(0, 0.35) * (np.cos(a) * (gx / W - 0.5) + np.sin(a) * (gy / H - 0.5)))
    if rng.random() < 0.3:
        gxy = rng.uniform([0, 0], [W, H])
        img += rng.uniform(20, 90) * np.exp(-(((gx - gxy[0]) ** 2 + (gy - gxy[1]) ** 2) / (2 * rng.uniform(15, 60) ** 2)))
    sigma = rng.uniform(0, 1.6)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, rng.uniform(0, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 95))])
    img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return img, quad, occ


def samples(rng: np.random.Generator, bgs: list[np.ndarray], negatives: int = 90) -> tuple[list[np.ndarray], list[int]]:
    gray, quad, occ = scene(rng, bgs)
    Hq = homography(quad)
    ij, pts = lattice_points(Hq)
    cells = cell_size(Hq, ij)
    X: list[np.ndarray] = []
    Y: list[int] = []
    inner = (ij[:, 0] >= 1) & (ij[:, 0] <= 7) & (ij[:, 1] >= 1) & (ij[:, 1] <= 7)
    for k in range(len(ij)):
        x, y = pts[k]
        if not (6 <= x < W - 6 and 6 <= y < H - 6) or cells[k] < 7:
            continue
        r = max(1, int(cells[k] * 0.12))
        xi, yi = int(x), int(y)
        cover = occ[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1].mean()
        if inner[k]:
            if cover > 0.15:
                continue  # hidden or half hidden: leave out
            w = float(np.clip(cells[k] * rng.uniform(0.6, 1.6), 12, 64))
            X.append(patch(gray, x + rng.normal(0, 0.6), y + rng.normal(0, 0.6), w, rng.uniform(0, 2 * np.pi), bool(rng.integers(2))))
            Y.append(1)
        else:
            w = float(np.clip(cells[k] * rng.uniform(0.5, 1.8), 12, 64))
            X.append(patch(gray, x, y, w, rng.uniform(0, 2 * np.pi), bool(rng.integers(2))))
            Y.append(0)
    cand = candidates(gray)
    inner_pts = pts[inner]
    inner_cells = cells[inner]
    picked = 0
    for p in cand[rng.permutation(len(cand))]:
        d = np.linalg.norm(inner_pts - p, axis=1)
        k = int(np.argmin(d))
        if d[k] < inner_cells[k] * 0.35:
            continue
        w = float(rng.choice(SCALES) * rng.uniform(0.85, 1.15))
        X.append(patch(gray, p[0], p[1], w, rng.uniform(0, 2 * np.pi), bool(rng.integers(2))))
        Y.append(0)
        picked += 1
        if picked >= negatives:
            break
    return X, Y


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    bgs = backgrounds(rng)
    tiles = []
    for k in range(6):
        g, q, _ = scene(rng, bgs)
        c = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        Hq = homography(q)
        ij, pts = lattice_points(Hq, 1, 7)
        for p in pts:
            cv2.circle(c, tuple(int(v) for v in p), 2, (0, 255, 0), -1)
        tiles.append(cv2.resize(c, (320, 240)))
    sheet = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])
    cv2.imwrite('/tmp/synth.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 45])
    X, Y = samples(rng, bgs)
    print('one scene:', len(X), 'patches', sum(Y), 'positives')
