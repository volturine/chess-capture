"""Train the board-placement classifier.

Given the board rectified with one cell of margin (10×10 cells at 8 px per cell), decide
whether this 8×8 placement is the real board or one shifted by whole rows or columns.

  uv run --with torch --with opencv-python-headless --with numpy --with onnx python3 placement.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

import real
import synth
from common import homography

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'static' / 'models' / 'placement.onnx'
CELL = 8
SIZE = CELL * 10
HOLDOUT = {'angle-1358-640', 'angle-1362-640'}
SHIFTS = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0)]


def rectify(gray: np.ndarray, Hq: np.ndarray, i0: float, j0: float) -> np.ndarray:
    """Rectified view of lattice cells i0-1 .. i0+9, j0-1 .. j0+9 (matches placement.ts).

    Hq maps unit board coordinates (u, v) in [0, 1] to image pixels; lattice = 8 × unit.
    """
    lattice = Hq @ np.diag([1 / 8, 1 / 8, 1.0])
    T = np.array([[1 / CELL, 0, i0 - 1], [0, 1 / CELL, j0 - 1], [0, 0, 1]], np.float64)
    M = lattice @ T
    out = cv2.warpPerspective(gray, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out -= out.mean()
    out /= out.std() + 4.0
    return out


def jitter(quad: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    side = np.mean([np.linalg.norm(quad[k] - quad[(k + 1) % 4]) for k in range(4)]) / 8
    return quad + rng.normal(0, amount * side, quad.shape)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = np.rot90(x, int(rng.integers(4)))
    if rng.random() < 0.5:
        x = x[:, ::-1]
    if rng.random() < 0.5:
        x = -x  # light/dark swap
    return np.ascontiguousarray(x)


GROUP = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def photometric(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    x = x * rng.uniform(0.7, 1.3) + rng.normal(0, rng.uniform(0, 0.15), x.shape).astype(np.float32)
    return x


def group_from(gray: np.ndarray, quad: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """True placement first, then its four one-cell shifts and one random two-cell shift."""
    Hq = homography(jitter(quad, rng, 0.1))
    far = SHIFTS[int(rng.integers(len(SHIFTS)))]
    while abs(far[0]) + abs(far[1]) < 2:
        far = SHIFTS[int(rng.integers(len(SHIFTS)))]
    return np.stack([augment(photometric(rectify(gray, Hq, di, dj), rng), rng) for di, dj in GROUP + [far]])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 5 * 5, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.f(x))


class Stacked(nn.Module):
    """Candidates arrive stacked as one [1, 1, N*80, 80] image (OpenCV.js has no 4-D blobs)."""

    def __init__(self, net: Net):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Raw logits: the app ranks placements against each other, and a sigmoid would
        # saturate confident scores into ties.
        return self.net(x.reshape(-1, 1, SIZE, SIZE)).reshape(1, 1, -1, 1)


def dataset(scenes: int, seed: int) -> np.ndarray:
    """Groups of placements [G, 6, 1, 80, 80]; index 0 of each group is the true board."""
    rng = np.random.default_rng(seed)
    G: list[np.ndarray] = []
    for name, quad in real.boards().items():
        if name in HOLDOUT:
            continue
        gray = real.load(name)
        for _ in range(60):
            G.append(group_from(gray, quad, rng))
    n_real = len(G)
    bgs = synth.backgrounds(rng)
    t0 = time.time()
    for k in range(scenes):
        gray, quad, _ = synth.scene(rng, bgs)
        G.append(group_from(gray, quad, rng))
        if k % 2000 == 0:
            print(f'  synth {k}/{scenes} {time.time() - t0:.0f}s', flush=True)
    print(f'train {len(G)} groups ({n_real} real)')
    return np.stack(G).astype(np.float16)[:, :, None]


def evaluate(net: Net, device: str) -> None:
    """For every real board: does the true placement score above all its shifts?"""
    net.eval()
    for name, quad in sorted(real.boards().items()):
        gray = real.load(name)
        Hq = homography(quad)
        cands = [(0, 0)] + SHIFTS
        # Average over the eight symmetries of the square, as the app does.
        views = []
        for di, dj in cands:
            r = rectify(gray, Hq, di, dj)
            views += [np.ascontiguousarray(np.rot90(r, k)[:, ::-1] if f else np.rot90(r, k)) for k in range(4) for f in (False, True)]
        xb = torch.from_numpy(np.stack(views)[:, None]).float().to(device)
        with torch.no_grad():
            p = net(xb).squeeze(1).cpu().numpy().reshape(len(cands), 8).mean(axis=1)
        best = cands[int(np.argmax(p))]
        tag = 'HOLDOUT' if name in HOLDOUT else 'train'
        print(f'  {tag:7} {name}: true {p[0]:.2f}, best wrong {p[1:].max():.2f} -> picks {best}{"  OK" if best == (0, 0) else "  WRONG"}')


def main() -> None:
    scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    groups = torch.from_numpy(dataset(scenes, 11))
    net = Net().to(device)
    epochs = 12
    batch = 64
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(groups) // batch + 1))
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(groups))
        total = 0.0
        right = 0
        for k in range(0, len(perm), batch):
            gb = groups[perm[k:k + batch]].float().to(device)  # [B, 6, 1, 80, 80]
            B, C = gb.shape[:2]
            logits = net(gb.reshape(B * C, 1, SIZE, SIZE)).reshape(B, C)
            # The true placement must win against its own shifts.
            loss = loss_fn(logits, torch.zeros(B, dtype=torch.long, device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * B
            right += int((logits.argmax(1) == 0).sum())
        print(f'epoch {epoch + 1}: loss {total / len(groups):.4f}  train top-1 {right / len(groups):.3f}', flush=True)
    evaluate(net, device)
    net = net.cpu().eval()
    torch.save(net.state_dict(), Path(__file__).with_name('placement.pt'))
    torch.onnx.export(Stacked(net), torch.zeros(1, 1, SIZE * 3, SIZE), str(OUT), input_names=['boards'], output_names=['p'],
                      dynamic_axes={'boards': {2: 'h'}, 'p': {2: 'n'}}, opset_version=11, dynamo=False)
    print('exported', OUT, OUT.stat().st_size, 'bytes')


def export_saved() -> None:
    net = Net()
    net.load_state_dict(torch.load(Path(__file__).with_name('placement.pt')))
    net.eval()
    torch.onnx.export(Stacked(net), torch.zeros(1, 1, SIZE * 3, SIZE), str(OUT), input_names=['boards'], output_names=['p'],
                      dynamic_axes={'boards': {2: 'h'}, 'p': {2: 'n'}}, opset_version=11, dynamo=False)
    print('exported', OUT, OUT.stat().st_size, 'bytes')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'export':
        export_saved()
    else:
        main()
