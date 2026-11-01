"""Train the x-corner patch classifier and export it to ONNX for OpenCV.js.

  uv run --with torch --with opencv-python-headless --with numpy --with onnx python3 train.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import real
import synth
from common import PATCH, SCALES, candidates, cell_size, homography, lattice_points, patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'static' / 'models' / 'xcorner.onnx'
HOLDOUT = {'angle-1362-640'}


class Net(nn.Module):
    def __init__(self, c1: int = 8, c2: int = 16):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, c1, 3), nn.BatchNorm2d(c1), nn.ReLU(),
            nn.Conv2d(c1, c1, 3), nn.BatchNorm2d(c1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3), nn.BatchNorm2d(c2), nn.ReLU(),
            nn.Conv2d(c2, c2, 3), nn.BatchNorm2d(c2), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c2 * 2 * 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.f(x))


def dataset(scenes: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X: list[np.ndarray] = []
    Y: list[int] = []
    for name, quad in real.boards().items():
        if name in HOLDOUT:
            continue
        x, y = real.samples(name, quad, rng, 14)
        X += x
        Y += y
    n_real = len(X)
    bgs = synth.backgrounds(rng)
    t0 = time.time()
    for k in range(scenes):
        x, y = synth.samples(rng, bgs)
        X += x
        Y += y
        if k % 500 == 0:
            print(f'  synth {k}/{scenes} {time.time() - t0:.0f}s', flush=True)
    Xa = np.stack(X).astype(np.float16)[:, None]
    Ya = np.array(Y, np.float32)
    # Validation: held-out real photos plus fresh synthetic scenes.
    vrng = np.random.default_rng(seed + 99)
    VX: list[np.ndarray] = []
    VY: list[int] = []
    for name in HOLDOUT:
        x, y = real.samples(name, real.boards()[name], vrng, 2)
        VX += x
        VY += y
    print(f'train {len(Ya)} patches ({n_real} real, {int(Ya.sum())} positive); val {len(VY)}')
    return Xa, Ya, np.stack(VX).astype(np.float32)[:, None], np.array(VY, np.float32)


def candidate_eval(net: Net, device: str) -> None:
    """Point-level precision/recall on held-out photos, scoring candidates as the app does."""
    net.eval()
    for name in sorted(HOLDOUT):
        quad = real.boards()[name]
        gray = real.load(name)
        H = homography(quad)
        ij, pts = lattice_points(H, 1, 7)
        cells = cell_size(H, ij)
        cand = candidates(gray)
        P = np.stack([patch(gray, x, y, s) for x, y in cand for s in SCALES])[:, None]
        with torch.no_grad():
            p = torch.sigmoid(net(torch.from_numpy(P).float().to(device))).cpu().numpy().reshape(len(cand), len(SCALES)).max(axis=1)
        d = np.array([np.min(np.linalg.norm(pts - c, axis=1) / cells) for c in cand])
        pos = d < 0.25
        neg = d > 0.35
        for t in (0.3, 0.5, 0.7):
            keep = p >= t
            tp = int((keep & pos).sum())
            fp = int((keep & neg).sum())
            print(f'  {name} t={t}: kept {int(keep.sum())}, true corners {tp}/{int(pos.sum())}, clutter {fp}/{int(neg.sum())}')


def main() -> None:
    scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    X, Y, VX, VY = dataset(scenes, 7)
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 16
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * (len(Y) // 512 + 1))
    pos_weight = torch.tensor([(len(Y) - Y.sum()) / max(1, Y.sum())], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.clamp(max=4))
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)
    vx = torch.from_numpy(VX).to(device)
    vy = torch.from_numpy(VY).to(device)
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(Yt))
        total = 0.0
        for k in range(0, len(perm), 512):
            idx = perm[k:k + 512]
            xb = Xt[idx].float().to(device)
            # Light/dark swap keeps an x-corner an x-corner.
            flip = torch.rand(len(idx), device=device) < 0.5
            xb[flip] = -xb[flip]
            yb = Yt[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(net(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(vx).squeeze(1))
            acc = ((pv > 0.5) == (vy > 0.5)).float().mean().item()
            rec = ((pv > 0.5) & (vy > 0.5)).sum().item() / max(1, (vy > 0.5).sum().item())
            prec = ((pv > 0.5) & (vy > 0.5)).sum().item() / max(1, (pv > 0.5).sum().item())
        print(f'epoch {epoch + 1}: loss {total / len(Yt):.4f}  val acc {acc:.3f} recall {rec:.3f} precision {prec:.3f}', flush=True)
    candidate_eval(net, device)
    net = net.cpu().eval()
    torch.save(net.state_dict(), Path(__file__).with_name('xcorner.pt'))
    export(net)


class Stacked(nn.Module):
    """OpenCV.js cannot build 4-D batches, so patches arrive stacked as one [1, 1, N*21, 21] image."""

    def __init__(self, net: Net):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x.reshape(-1, 1, PATCH, PATCH))).reshape(1, 1, -1, 1)


def export(net: Net) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Stacked(net.eval()), torch.zeros(1, 1, PATCH * 4, PATCH), str(OUT), input_names=['patches'], output_names=['p'],
        dynamic_axes={'patches': {2: 'h'}, 'p': {2: 'n'}}, opset_version=11, dynamo=False,
    )
    print('exported', OUT, OUT.stat().st_size, 'bytes')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'export-random':
        export(Net())
    else:
        main()
