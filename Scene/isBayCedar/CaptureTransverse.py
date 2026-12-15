"""D3D12 transverse gradient controls on the same 196³ GP mixture and camera.

With Falcor Release bindings, run CaptureTransverse.py baseline mean moment projected flat.
The primary-ray archive and its signatures exclude the normals being varied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from NormalHistogram import BASE, NormalHistogram
from ValidateJointNormal import CHECK, KEY


MODES = dict(baseline=0, mean=1, recenter=5, keep=6, moment=2, projected=3, flat=4)


def save_rays(out, hit, depth, albedo):
    """Retain individual rays for locating even a single depth or color mismatch."""
    rays = dict(hit=hit, depth=depth, albedo=albedo)
    signature = hashlib.sha256()
    signatures = {}
    for key, values in rays.items():
        data = np.ascontiguousarray(values)
        signature.update(data)
        signatures[key] = hashlib.sha256(data).hexdigest()
    np.savez_compressed(out/'primary-rays.npz', **rays)
    return dict(signature=signature.hexdigest(), signatures=signatures)


def capture(work, name, spp):
    import falcor as f
    from RenderGPIS import CAMERA, HERE, cedar_graph
    from RenderNormalMaterial import features, read
    from RenderVisibilityLOD import SEED, capture_gpis, configure

    model = (BASE/'mixture-196/shared.vdb').resolve(strict=True)
    out = work/'validation'/name
    out.mkdir(parents=True, exist_ok=True)
    seed = SEED+98765
    options = dict(sdfTransverseMode=MODES[name], seed=seed)
    if MODES[name] in (2,3,4,6):
        options['sdfTransverseFile'] = str((work/'axes.bin').resolve(strict=True))
    app = f.Testbed(width=640, height=400, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(CAMERA)
    scene = json.loads((HERE/'geometry/model.json').read_text(encoding='utf-8'))
    info = configure(app, scene, 196, 'detail', 0)
    config = json.loads((CHECK/'lit.json').read_text(encoding='utf-8'))[KEY]
    if any(not np.allclose(value, config[k]) for k, value in info.items()):
        raise ValueError('Camera differs from the mesh reference')
    h, w = info['height'], info['width']

    def graph_for(primary):
        graph = cedar_graph(app.create_render_graph('JointGuides' if primary else 'JointLit'), model,
                            primary=primary)
        for output in (('GPIS.normalDepth', 'GPIS.color') if primary else ('Accumulate.output',)):
            graph.mark_output(output)
        app.render_graph = graph
        graph.get_pass('GPIS').set_properties(options)
        return graph

    graph = graph_for(True)
    hist = NormalHistogram()
    sums = np.zeros((h, w, 15), np.float64)
    hits = np.empty((spp, h, w), np.bool_)
    depths = np.empty((spp, h, w), np.float32)
    colors = np.empty((spp, h, w, 3), np.float32)
    for i in range(spp):
        app.frame()
        rgba = read(graph, 'GPIS.color', h, w)
        guide = read(graph, 'GPIS.normalDepth', h, w)
        hit = rgba[..., 3] > 0.
        if not np.array_equal(hit, guide[..., 3] >= 0.):
            raise ValueError('Albedo and normal masks differ')
        hits[i], depths[i], colors[i] = hit, guide[..., 3], rgba[..., :3]
        hist.add_gpis(hit, guide[..., :3])
        sums += features(hit, guide[..., :3], rgba[..., :3])
        if i == 0 or (i+1) % 512 == 0:
            print(name, 'guides', i+1, 'coverage', sums[..., 0].mean()/(i+1), flush=True)
    if not (np.isfinite(depths).all() and np.isfinite(colors).all() and np.isfinite(sums).all()):
        raise ValueError('Non-finite primary output')
    np.savez(out/'primary.npz', features=sums/spp, spp=spp)
    hist.save(work/'hist'/(name+'.npz'))
    meta = dict(model=str(model), name=name, spp=spp, camera=info, **options,
                **save_rays(out, hits, depths, colors))
    print(name, meta['signature'], flush=True)

    graph = graph_for(False)
    capture_gpis(app, graph, info, model, 'lit', spp, out/'lit', seed)
    # capture_gpis reloads the VDB. Confirm the selected completion survived the reload.
    if graph.get_pass('GPIS').properties['sdfTransverseMode'] != MODES[name]:
        raise RuntimeError('Unexpected transverse gradient mode')
    (out/'capture.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=BASE/'transverse-196')
    parser.add_argument('--spp', type=int, default=2048)
    parser.add_argument('names', nargs='+', choices=MODES)
    args = parser.parse_args()
    if args.spp <= 0 or args.spp % 8:
        parser.error('Use a positive multiple of 8 samples')
    if len(args.names) == 1:
        capture(args.work, args.names[0], args.spp)
    else:
        # Start from the same device, scene and frame state for every mode.
        for name in args.names:
            subprocess.run([sys.executable, '-B', __file__, '--work', str(args.work),
                            '--spp', str(args.spp), name], check=True)


if __name__ == '__main__':
    main()
