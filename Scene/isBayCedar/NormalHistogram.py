"""First-hit world-normal histograms for the 40 x 25 Bay Cedar detail view.

With Falcor's Release bindings, run 'mesh' or 'gpis --model FILE.vdb --name NAME'.
Use '--check FILE.npz' to verify coverage and raw mean Y against saved features.
'compare mesh NAME' only needs NumPy. Names are relative to --out.
"""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[2] / 'build/isBayCedar'
OUT = BASE / 'mixture-196/hist'
HEIGHT, WIDTH = 25, 40
TILE_H, TILE_W = 5, 8
NY, NPHI = 12, 24


class NormalHistogram:
    """Accumulate each hit in a direction bin before applying pixel filtering."""

    def __init__(self):
        r, c = np.indices((HEIGHT, WIDTH))
        self.tiles = (r // TILE_H) * (WIDTH // TILE_W) + c // TILE_W
        self.counts = np.zeros((HEIGHT // TILE_H, WIDTH // TILE_W, NY, NPHI), np.float64)
        self.sum_y = 0.
        self.spp = 0

    @staticmethod
    def _bins(hit, normal, shape):
        if hit.shape != shape or normal.shape != (*shape, 3) or hit.dtype != np.bool_:
            raise ValueError(f'Expected a boolean mask of shape {shape} and world-space XYZ normals')
        n = normal[hit].astype(np.float64)
        if not np.allclose((n*n).sum(axis=-1), 1., atol=.003):
            raise ValueError('Invalid hit normals')
        # Equal solid angle dOmega = dy dphi. Preserve orientation, including the sign of y.
        x, y, z = n.T
        iy = np.clip(((y+1.)*(NY/2)).astype(int), 0, NY-1)
        iphi = ((np.arctan2(z, x) % (2*np.pi)) * (NPHI/(2*np.pi))).astype(int) % NPHI
        bins = np.zeros(shape, dtype=int)
        bins[hit] = iy*NPHI + iphi
        return bins

    def _add(self, hit, bins, y, weight):
        # Independent direction samples must not be blended into one normal by the tent.
        indices = self.tiles[hit]*(NY*NPHI) + bins[hit]
        np.add.at(self.counts.ravel(), indices, weight)
        self.sum_y += weight * y[hit].sum(dtype=np.float64)

    def add_gpis(self, hit, normal):
        # GPIS already draws a tent-distributed camera ray per pixel.
        bins = self._bins(hit, normal, (HEIGHT, WIDTH))
        self._add(hit, bins, normal[..., 1], 1.)
        self.spp += 1

    def add_mesh(self, hit, normal, dx, dy):
        bins = self._bins(hit, normal, (HEIGHT+2, WIDTH+2))
        # Same four source subimages as RenderVisibilityLOD.tent, including the guard band.
        for r, wy in ((1, 1-abs(dy)), (2 if dy < 0 else 0, abs(dy))):
            for c, wx in ((1, 1-abs(dx)), (2 if dx < 0 else 0, abs(dx))):
                s = np.s_[r:r+HEIGHT, c:c+WIDTH]
                self._add(hit[s], bins[s], normal[s][..., 1], wy*wx)
        self.spp += 1

    def result(self):
        total = self.counts.sum()
        if not np.isfinite(self.sum_y) or not total > 0:
            raise ValueError('No valid normal samples')
        tile_mass = self.counts.sum(axis=(-1, -2))
        mass = tile_mass[..., None, None]
        tile_hist = np.divide(self.counts, mass, out=np.zeros_like(self.counts), where=mass > 0)
        return dict(hist=self.counts.sum(axis=(0, 1))/total, tile_hist=tile_hist, tile_mass=tile_mass,
                    mean_y=self.sum_y/total, coverage=total/(HEIGHT*WIDTH*self.spp), spp=self.spp,
                    y_edges=np.linspace(-1., 1., NY+1), phi_edges=np.linspace(0., 2*np.pi, NPHI+1))

    def save(self, path):
        data = self.result()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        return data


def compare(reference, candidate):
    """TV of normals given a hit, locally given a hit and tile, and jointly with tile."""
    with np.load(reference) as p, np.load(candidate) as q:
        for field in ('y_edges', 'phi_edges'):
            if not np.array_equal(p[field], q[field]):
                raise ValueError('Direction bins differ')
        if p['tile_mass'].shape != q['tile_mass'].shape:
            raise ValueError('Spatial partitions differ')
        tp, tq = p['tile_hist'], q['tile_hist']
        a, b = p['tile_mass']/p['spp'], q['tile_mass']/q['spp']
        common = np.minimum(a, b)
        local = .5*np.abs(tp-tq).sum(axis=(-1, -2))
        joint_p = tp*(a/a.sum())[..., None, None]
        joint_q = tq*(b/b.sum())[..., None, None]
        return dict(tv=float(.5*np.abs(p['hist']-q['hist']).sum()),
                    tile_tv=float(np.average(local, weights=common)) if common.sum() else None,
                    joint_tv=float(.5*np.abs(joint_p-joint_q).sum()),
                    reference_mean_y=float(p['mean_y']), mean_y=float(q['mean_y']),
                    reference_coverage=float(p['coverage']), coverage=float(q['coverage']))


def render(model, spp):
    import falcor as f
    from RenderGPIS import CAMERA, HERE, cedar_graph
    from RenderNormalMaterial import read
    from RenderVisibilityLOD import SEED, configure, jitter, mesh_graph

    mesh = model is None
    app = f.Testbed(width=640, height=400, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    meta = json.loads((HERE/'geometry/model.json').read_text(encoding='utf-8'))
    if mesh:
        app.load_scene(HERE/'isBayCedar.pyscene', build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
        if app.scene.stats['instancedTriangleCount'] != meta['triangles']+2:
            raise RuntimeError('Unexpected triangle count')
    else:
        app.load_scene(CAMERA)
    info = configure(app, meta, 196, 'detail', int(mesh))
    if (info['height'], info['width']) != (HEIGHT, WIDTH):
        raise ValueError('Unexpected detail camera resolution')
    if mesh:
        graph = mesh_graph(app, '196-detail-original')
        graph.mark_output('Mesh.guideNormalW')
        graph.mark_output('Mesh.diffuseOpacity')
        app.frame()  # GBufferRT installs the new jitter pattern after the resize.
    else:
        graph = cedar_graph(app.create_render_graph('JointGuides'), model, primary=True)
        graph.mark_output('GPIS.normalDepth')
        graph.mark_output('GPIS.color')
        app.render_graph = graph
        graph.get_pass('GPIS').set_properties(dict(seed=SEED+98765))

    hist = NormalHistogram()
    for i in range(spp):
        app.frame()
        if mesh:
            pos = read(graph, 'Mesh.posW', HEIGHT+2, WIDTH+2)
            normal = read(graph, 'Mesh.guideNormalW', HEIGHT+2, WIDTH+2)[..., :3]
            hist.add_mesh(pos[..., 1] > 1.e-4, normal, *jitter(pos, info))
        else:
            hit = read(graph, 'GPIS.color', HEIGHT, WIDTH)[..., 3] > 0.
            guide = read(graph, 'GPIS.normalDepth', HEIGHT, WIDTH)
            if not np.array_equal(hit, guide[..., 3] >= 0.):
                raise ValueError('Inconsistent GPIS primary masks')
            hist.add_gpis(hit, guide[..., :3])
        if i == 0 or (i+1) % 512 == 0:
            print('spp', i+1, 'mean_y', hist.result()['mean_y'], flush=True)
    return hist


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('mesh', 'gpis', 'compare'))
    p.add_argument('names', nargs='*', help='Reference and candidate names for compare')
    p.add_argument('--model', type=Path, help='196^3 VDB for gpis')
    p.add_argument('--name')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--samples', type=int, default=2048)
    p.add_argument('--check', type=Path, help='Archived first moments with features and spp')
    args = p.parse_args()
    if args.mode == 'compare':
        if len(args.names) < 2:
            p.error('compare needs a reference and at least one candidate')
        paths = [args.out/f'{name}.npz' for name in args.names]
        print(json.dumps({path.stem: compare(paths[0], path) for path in paths[1:]}, indent=2))
        return
    if args.names or args.samples <= 0 or (args.mode == 'gpis') != (args.model is not None):
        p.error('Use mesh or gpis --model FILE.vdb with a positive sample count')
    name = args.name or ('mesh' if args.mode == 'mesh' else args.model.stem)
    dest = args.out/f'{name}.npz'
    data = render(args.model, args.samples).save(dest)
    print(dest, 'coverage', data['coverage'], 'mean_y', data['mean_y'], flush=True)
    if args.check:
        with np.load(args.check) as ref:
            feat = ref['features']
            expected = (feat[..., 0].mean(), feat[..., 9].sum()/feat[..., 0].sum())
            if int(ref['spp']) != args.samples or feat.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError('Archived sample count or resolution differs')
            np.testing.assert_allclose([data['coverage'], data['mean_y']], expected, atol=1.e-6, rtol=0.)
            print('Archived coverage and mean Y reproduced', flush=True)


if __name__ == '__main__':
    main()
