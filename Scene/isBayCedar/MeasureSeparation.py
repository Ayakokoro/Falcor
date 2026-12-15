"""CPU diagnostics at mesh hits used for the 196³ Bay Cedar separation fit.

Example: python -B Scene/isBayCedar/MeasureSeparation.py build/isBayCedar/mixture-196/shared

All statistics weight hits equally. The principal axis is the direction of
largest precision (shortest correlation length), evaluated after interpolating
the tensor. The angle to the mesh shading normal measures the alignment of
this parameter with each reference observation.
"""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / 'build/isBayCedar'
FIELD = ROOT / 'visibility-fit-196/base/field.json'
AXIS_GAP = .05
UNPACK = [[0, 3, 4], [3, 1, 5], [4, 5, 2]]
OFFSETS = np.array(list(np.ndindex(2, 2, 2)))


def stencil(xyz, shape, h):
    """XYZ queries, flattened ZYX storage, and analytic world-space derivatives."""
    limit = np.array(shape[::-1]) - 1
    if not np.isfinite(xyz).all() or (xyz < 0).any() or (xyz > limit).any():
        raise ValueError('Training hit outside the field')
    cell = np.minimum(xyz.astype(np.int64), limit - 1)
    stride = np.array([1, shape[2], shape[2]*shape[1]])
    indices = (cell @ stride)[:, None] + OFFSETS @ stride
    u = xyz[:, None, :] - cell[:, None, :]
    x, y, z = np.where(OFFSETS, u, 1-u).transpose(2, 0, 1)
    dx, dy, dz = (2*OFFSETS.T-1)/h
    return indices, x*y*z, np.stack((dx*y*z, x*dy*z, x*y*dz), axis=-1)


def principal(q):
    values, vectors = np.linalg.eigh(q)
    if not np.isfinite(values).all() or (values[:, 0] <= 0).any():
        raise ValueError('Expected positive definite interpolated precision')
    valid = values[:, 2] - values[:, 1] >= AXIS_GAP*values[:, 2]
    return vectors[:, :, 2], valid


def angle(a, b):
    dot = np.einsum('ij,ij->i', a, b)
    return np.degrees(np.arccos(np.minimum(np.abs(dot), 1.)))


def measure(folder, xyz, normals):
    """Compare the two sets of fitted grid parameters at the supplied grid positions."""
    folder = Path(folder)
    info = json.loads(FIELD.read_text(encoding='utf-8'))
    shape, h = info['shape'], info['voxel_size']
    xyz, normals = np.asarray(xyz), np.asarray(normals)
    count = len(xyz)
    if count == 0 or xyz.shape != (count, 3) or normals.shape != xyz.shape:
        raise ValueError('Expected nonempty matching [N,3] positions and normals')

    nodes = int(np.prod(shape))

    def read(name, channels=1):
        data = np.memmap(folder / (name+'.f32'), mode='r', dtype='<f4')
        return data.reshape(nodes, channels) if channels > 1 else data.reshape(nodes)

    def norm(x):
        return np.linalg.norm(x, axis=(1, 2))

    meta = folder / 'mixture.json'
    mode = json.loads(meta.read_text(encoding='utf-8'))['mode'] if meta.exists() else None
    m1, s1 = read('mean'), read('sigma')
    m2 = read('mean2') if mode in ('means', 'full') or (folder/'mean2.f32').exists() else m1
    s2 = read('sigma2') if mode == 'full' or (folder/'sigma2.f32').exists() else s1
    q1, q2 = read('precision', 6), read('precision2', 6)

    gap, distance, axes, n1, n2 = np.full((5, count), np.nan)
    grad_sq = 0.
    valid1 = valid2 = 0
    batch = 32768
    for start in range(0, count, batch):
        sl = slice(start, start + batch)
        n = normals[sl].astype(float)
        length = np.linalg.norm(n, axis=1)
        if not np.isfinite(length).all() or (length == 0).any():
            raise ValueError('Invalid mesh normals')
        n /= length[:, None]
        ix, w, dw = stencil(xyz[sl].astype(float), shape, h)

        # Interpolation and differentiation are linear in the corner means.
        dm = m1[ix].astype(float) - m2[ix]
        mu = np.einsum('ij,ij->i', w, dm)
        grad = np.einsum('ijk,ij->ik', dw, dm)
        grad_sq += np.square(grad).sum()
        sigma = .5*np.einsum('ij,ij->i', w, s1[ix].astype(float) + s2[ix])
        if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma < 0).any():
            raise ValueError('Invalid mean or amplitude')
        np.divide(np.abs(mu), sigma, out=distance[sl], where=sigma > 0)

        a, b = (np.einsum('ij,ijk->ik', w, q[ix])[:, UNPACK] for q in (q1, q2))
        u, ok1 = principal(a)
        v, ok2 = principal(b)
        gap[sl] = 2*norm(a-b)/(norm(a)+norm(b))
        valid1 += int(ok1.sum())
        valid2 += int(ok2.sum())
        # Use a common subset for the two individual and best-of-two angles.
        ok = ok1 & ok2
        axes[sl][ok] = angle(u[ok], v[ok])
        n1[sl][ok] = angle(u[ok], n[ok])
        n2[sl][ok] = angle(v[ok], n[ok])

    def median(x):
        return float(np.median(x)) if len(x) else None

    valid = np.isfinite(axes)
    axes, n1, n2 = axes[valid], n1[valid], n2[valid]
    distance = distance[np.isfinite(distance)]
    return dict(hits=count, axis_gap_threshold=AXIS_GAP,
                first_axis_valid=valid1, second_axis_valid=valid2, axis_valid=len(axes),
                axis_angle_p50=median(axes),
                axis_gt45_fraction=float(np.mean(axes > 45)) if len(axes) else None,
                first_normal_angle_p50=median(n1), second_normal_angle_p50=median(n2),
                best_normal_angle_p50=median(np.minimum(n1, n2)),
                relative_frobenius_p50=median(gap),
                mean_gradient_rms=float(np.sqrt(grad_sq/count)),
                separation_valid=len(distance), separation_p50=median(distance),
                separated_fraction=float(np.mean(distance > .25)) if len(distance) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT/'separation-196')
    parser.add_argument('models', type=Path, nargs='+', help='Model directories containing fitted/')
    args = parser.parse_args()
    with np.load(args.work/'targets.npz', allow_pickle=False) as f:
        xyz, normals = f['xyz'], f['normals']
    out = args.work/'diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        result = measure(model/'fitted', xyz, normals)
        path = out/(model.name+'.json')
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(path, result, flush=True)


if __name__ == '__main__':
    main()
