"""Fit stationary or nonstationary GPIS parameters on complete flights."""

import argparse
import json
import math
import time

import numpy as np
import torch

from Design import OUT, DIR, N, SIDE
from Measure import unpack
from Volume import MODES, initial, slabs
from Line import clear
from Fit import sample_batch, group_loss, decode, project, prior


def mean_field(n):
    """Volume-weighted probability of air at each trilinear node."""
    x = (torch.arange(N, device="cuda") + 0.5) * n / N
    weights = (1.0 - abs(x - torch.arange(n + 1, device="cuda")[:, None])).clamp_min_(0.0)
    weights /= weights.sum(1, keepdim=True)
    a = torch.from_numpy(~unpack()).cuda().float()
    a = (weights @ a.reshape(N, -1)).view(n + 1, N, N)
    a = weights @ a @ weights.T
    return torch.special.ndtri(a.clamp(0.005, 0.995))


def fit(args, method, n, data, groups, mean=None):
    # n=0 is one parameter vector for the entire stationary ensemble.
    tag = f"{method}-{n}"
    start = torch.tensor(initial(method, max(1, n)), device="cuda")
    base = start[0, 0, 0, 2:].rsqrt()
    start[..., 2:] = 0.0
    if n:
        start[..., 0] = mean
    else:
        start = start[:1, :1, :1].clone()
    latent = start.clone().requires_grad_()
    opt = torch.optim.Adam([latent], lr=args.lr, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t = time.perf_counter()
    logs = []
    chunk = []
    mode = MODES[method]
    total = args.steps if n else args.stationary_steps
    for j in range(total):
        opt.param_groups[0]["lr"] = args.lr * (0.035 + 0.965 * 0.5 * (1.0 + math.cos(math.pi * j / total)))
        if n:
            rays = sample_batch(data, args.batch, gen, groups)
            target = (rays[:, 7] > rays[:, 6]).float()
        else:
            idx = torch.randint(len(data), (args.batch,), generator=gen, device="cuda")
            rays = data.index_select(0, idx)
            target = rays[:, 7]  # fractional clear probability from wave covariance
        opt.zero_grad(set_to_none=True)
        grid = decode(latent, base, method)
        if not n:
            grid = grid.expand(2, 2, 2, 8).contiguous()
        prob = clear(grid, rays, mode, int(rng.integers(1, 2**32)), args.step)
        e = 0.5 * (prob[:, 0] + prob[:, 1]) - target
        f = 0.5 * (prob[:, 2] + prob[:, 3]) - target
        loss = (e * f).mean()
        if n:
            joint = loss + args.moment * group_loss(prob, rays) + args.reg * prior(latent, start)
        else:
            joint = loss
        joint.backward()
        if not n:  # known target porosity, also fixes the entrance term
            latent.grad[..., 0].zero_()
        opt.step()
        with torch.no_grad():
            project(latent, method)
        chunk.append(loss.detach())
        if j == 0 or (j + 1) % 200 == 0 or j + 1 == total:
            value = torch.stack(chunk).mean().item()
            if not np.isfinite(value):
                raise RuntimeError("Failed to fit a finite field")
            chunk = []
            logs.append((j + 1, value))
            print(tag, j + 1, round(value, 7), "sec", round(time.perf_counter() - t, 2), flush=True)
    grid = decode(latent.detach(), base, method)
    if not n:
        grid = grid.expand(2, 2, 2, 8).contiguous()
    g = grid.cpu().numpy()
    stats = dict(
        args=vars(args),
        elapsed=time.perf_counter() - t,
        n=n,
        method=method,
        history=logs,
        mean_u=float(g[..., 0].mean()),
        mean_share=float((np.sin(g[..., 1]) ** 2).mean()),
        median_ell_mm=(SIDE / N / np.sqrt(np.median(g[..., 2:].reshape(-1, 6), axis=0))).tolist(),
    )
    (OUT / f"{tag}.json").write_text(json.dumps(stats, indent=2) + "\n")
    np.save(OUT / f"{tag}.npy", g)
    slabs(g, tag, DIR)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--levels", nargs="+", type=int, choices=(0, 8, 16, 32), default=[8, 16, 0])
    p.add_argument("--methods", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--stationary-steps", type=int, default=800)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=0.032)
    p.add_argument("--reg", type=float, default=0.0007)
    p.add_argument("--moment", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=74853)
    p.add_argument("--step", type=float, default=0.65)
    args = p.parse_args()
    if args.batch % 32 or min(args.steps, args.batch, args.lr, args.step, args.stationary_steps) <= 0:
        p.error("Positive steps and learning rate, batch a multiple of 32")
    for n in args.levels:
        path = "train.npy" if n else "stationary.npy"
        data = torch.from_numpy(np.load(OUT / path)).cuda()
        groups = torch.from_numpy(np.load(OUT / "groups.npy")).cuda() if n else None
        mean = mean_field(n) if n else None
        for method in args.methods:
            fit(args, method, n, data, groups, mean)


if __name__ == "__main__":
    main()
