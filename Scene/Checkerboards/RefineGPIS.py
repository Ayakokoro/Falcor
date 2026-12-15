"""Refine visibility on complete chords without any camera supervision."""
import argparse
import json
import sys

import numpy as np
import torch as t

from BakeGPIS import HERE, OUT

sys.path.insert(0, str(HERE.parent / "isBayCedar"))
from FitVisibility import Canopy, evaluate, load_chords, score


def refine(work, epochs=6):
    field = Canopy(work/"base")
    batch = 2048
    rays, train, test = load_chords(work/"chords.f32", field, batch)
    start = work/"fit/fitted"

    def read(name):
        data = np.fromfile(start/(name+".f32"), "<f4")[field.index]
        return t.from_numpy(data).cuda()/field.s0

    init = t.stack((read("mean")-field.u0, read("sigma").log()))
    residual = t.zeros_like(init, requires_grad=True)
    optimizer = t.optim.Adam([residual], lr=.05)
    rng = t.Generator(device="cuda").manual_seed(39143)
    weights = t.tensor([.05, .05, .9], device="cuda")
    history = {}

    def measure(epoch, update):
        stats = evaluate(field, rays, test, batch, update, f"refine-{epoch}")
        history[epoch] = stats
        return np.dot(stats["brier"], weights.tolist())

    best = init
    loss, chosen = measure(0, best), 0
    for epoch in range(1, epochs+1):
        order = train[t.randperm(len(train), device="cuda", generator=rng)]
        optimizer.param_groups[0]["lr"] = .065 * .8**(epoch-1)
        for chunk in order.split(batch*6):
            optimizer.zero_grad(set_to_none=True)
            params = field.params(init+residual)
            field.write(params)
            g = t.zeros_like(params)
            for ids in chunk.split(batch):
                samples, target = field.sample(rays[ids], 4, rng)
                objective = (score(samples, target)*weights).sum()/len(chunk)
                grad, = t.autograd.grad(objective, field.vol)
                g += grad.view(2, -1)[:, field.active]
            # Trust region around the first fit keeps a nonzero stochastic residual.
            ((g*params).sum() + .003*residual.square().mean()).backward()
            optimizer.step()
            with t.no_grad():
                residual[0].clamp_(-1.2, 1.2)
                residual[1].clamp_(-.9, .6)
        update = init+residual.detach()
        current = measure(epoch, update)
        if current < loss:
            loss, chosen, best = current, epoch, update
    dest = work/"refined"
    field.export(dest, best)
    stats = dict(weights=weights.tolist(), selected=chosen, stats=history)
    (dest/"refinement.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs="+", default=[16, 64])
    t.set_num_threads(4)
    for n in parser.parse_args().size:
        refine(OUT/str(n))
