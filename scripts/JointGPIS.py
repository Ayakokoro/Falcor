"""Bake sparse JGP1 geometry and conditional albedo from a closed textured mesh.

Example (resolution counts nodes)
    python scripts/JointGPIS.py Scene/GroovedPlate/GroovedPlate.obj build/JointGrid/Plate.gpis \
        --resolution 65 --lod 33 17 --fine-resolution 193

The offline solver uses NumPy and SciPy. Rendering needs only the selected .gpis.
All arrays use [z,y,x] storage. Positions, gradients and precision tensors use XYZ.
"""
from __future__ import annotations
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/windows-vs2022/bin/Release"
CHUNK = 131072
JSM = struct.Struct("<4sI4f")
FILE = struct.Struct("<4sIf")
OBJECT = struct.Struct("<9I11fI")
JOINT = struct.Struct("<I4f")
CORNERS = (np.arange(8)[:, None] >> np.arange(3)) & 1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def extract(mesh, path, fine, cells, samples, padding, albedo=None, binary=BIN):
    """Use the same BVH, clipping, stratification and sRGB decoding as the VDB baker."""
    exe = binary / ("MeshSDFBake.exe" if os.name == "nt" else "MeshSDFBake")
    cmd = [exe, mesh, path, "--joint-samples", "-r", str(fine), "--material-resolution", str(cells),
           "--samples-per-cell", str(samples), "--padding-fraction", str(padding)]
    if albedo is not None:
        cmd += ["--albedo", albedo]
    subprocess.run(cmd, check=True)


def observations(path):
    with path.open("rb") as stream:
        header = stream.read(JSM.size)
    require(len(header) == JSM.size, "Truncated JSM1 header")
    tag, n, *domain = JSM.unpack(header)
    origin, h = np.array(domain[:3]), domain[3]
    offset = JSM.size + 4*n**3
    size = path.stat().st_size - offset
    require(tag == b"JSM1" and n >= 3 and 0 < h < np.inf and np.isfinite(origin).all()
            and size > 0 and size % 40 == 0, "Invalid JSM1 observation stream")
    fine = np.memmap(path, "<f4", "r", offset=JSM.size, shape=(n, n, n))
    surface = np.memmap(path, "<f4", "r", offset=offset, shape=(size//40, 10))
    return origin, h, fine, surface


def compress(stream, data, dll):
    # A bounded frame is also the unit of validation and upload in TabulatedGPIS.
    fn = dll.blosc_compress_ctx
    fn.argtypes = (ct.c_int, ct.c_int, ct.c_size_t, ct.c_size_t, ct.c_void_p,
                   ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t, ct.c_int)
    for start in range(0, len(data), CHUNK):
        a = np.ascontiguousarray(data[start:start+CHUNK])
        buffer = ct.create_string_buffer(a.nbytes + 16)
        size = fn(5, 1, a.itemsize, a.nbytes, a.ctypes.data, buffer, len(buffer), b"lz4", 0, 1)
        require(size > 0, "Blosc compression failed")
        stream.write(struct.pack("<I", size))
        stream.write(buffer.raw[:size])


def corners(points, dims):
    """Trilinear support, including points exactly on the last plane."""
    points = np.clip(points, 0., dims-1)
    cell = np.minimum(np.floor(points).astype(np.int64), dims-2)
    f = points-cell
    stride = np.array([1, dims[0], dims[0]*dims[1]])
    index = (cell @ stride)[:, None] + (CORNERS @ stride)
    weights = np.where(CORNERS, f[:, None, :], 1.-f[:, None, :])
    return index, weights


def evaluate(grid, xyz, spacing):
    """Value and analytic world gradient of exactly the trilinear mean used by the shader."""
    index, w = corners(xyz, np.array(grid.shape[::-1]))
    v = grid.ravel()[index]
    x, y, z = w.transpose(2, 0, 1)
    dx, dy, dz = (2*CORNERS-1).T
    return np.column_stack(((v*x*y*z).sum(1), (v*y*z) @ dx / spacing,
                            (v*x*z) @ dy / spacing, (v*x*y) @ dz / spacing))


def fit_nodes(batches, dims, h, *, ridge=0.0005, min_sigma=0.008,
              length_bounds=((.08, 1.), (.15, 2.)), projection=.005, coupled=True):
    """Area splat sufficient statistics once, solve at nodes with positive mass only.

    batches() yields (index XYZ, area, [gS/h,dS,gL/h,dL], linear RGB).
    The SDF and the two residual scales are fixed before the conditional RGB solve.
    Setting coupled=False fits an intercept-only control with the same support
    and projection. Its intercept is the mean logit before projection.
    """
    dims = np.asarray(dims, np.int64)
    require(h > 0. and ridge > 0. and min_sigma > 0., "Invalid fit parameters")
    upper = np.triu_indices(12)
    # Assign each supported node a permanent accumulator slot. A new batch
    # touches only the rows in its own trilinear footprint. In particular,
    # never sort and copy all previous covariance records for every batch.
    slots = {}
    moments = np.empty((0, len(upper[0])+3), np.float64)
    for pos, area, features, rgb in batches():
        if not len(pos):
            continue
        require(np.isfinite(pos).all() and np.isfinite(features).all() and
                np.isfinite(area).all() and np.all(area >= 0.) and
                np.all((rgb >= 0.) & (rgb <= 1.)), "Invalid surface observations")
        require(np.all(pos >= -1.e-4) and np.all(pos <= dims-1+1.e-4), "Surface outside the joint grid")
        ids, basis = corners(pos, dims)
        w = area[:, None]*basis.prod(2)
        rows, cols = np.nonzero(w > 0.)
        if not len(rows):
            continue
        touched, local = np.unique(ids[rows, cols], return_inverse=True)
        splat = sparse.csr_matrix((w[rows, cols], (local, rows)), (len(touched), len(pos)))
        a = np.clip(rgb, 1.e-5, 1.-1.e-5)
        data = np.column_stack((np.ones(len(pos)), features, np.log(a/(1.-a))))
        chunk = splat @ np.column_stack((data[:, upper[0]]*data[:, upper[1]], rgb))
        rows = np.fromiter((slots.setdefault(int(k), len(slots)) for k in touched), np.int64, len(touched))
        if len(moments) < len(slots):
            # ndarray.resize zero-fills new rows. No views escape this loop.
            capacity = max(len(slots), len(moments) + max(4096, len(moments)//2))
            moments.resize((capacity, moments.shape[1]))
        moments[rows] += chunk
    require(len(slots) > 0, "No supported nodes")
    unsorted = np.fromiter(slots, dtype=np.int64)
    order = np.argsort(unsorted)
    keys = unsorted[order]
    del slots, unsorted
    # Weighted centering leaves the intercept unregularized.
    parameters = np.empty((len(keys), 14), np.float32)
    material = np.empty((len(keys), 36), np.float32)
    for start in range(0, len(keys), 16384):
        batch = slice(start, start+16384)
        m = moments[order[batch]]
        m /= m[:, :1]
        gram = np.zeros((len(m), 12, 12))
        gram[:, upper[0], upper[1]] = gram[:, upper[1], upper[0]] = m[:, :-3]
        center = gram[:, 0, 1:]
        cov = gram[:, 1:, 1:] - center[:, :, None]*center[:, None, :]
        sigmas, tensors = [], []
        for j, (lower, upper_bound) in zip((0, 4), length_bounds):
            # The GP mean is fixed. Measure value errors about zero and slope
            # fluctuations about their local average. Bound unobserved axes.
            v = np.maximum(gram[:, j+1, j+1], min_sigma**2)
            c = cov[:, j+1:j+4, j+1:j+4]
            eig, vec = np.linalg.eigh(c)
            lam = np.clip(eig / v[:, None], 1./upper_bound**2, 1./lower**2)
            q = (vec * (lam / h**2)[:, None, :]) @ vec.transpose(0, 2, 1)
            tensors.append(q[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
            sigmas.append(h*np.sqrt(v))
        s, l = sigmas
        parameters[batch] = np.column_stack((np.hypot(s, l), np.arctan2(l, s), *tensors))
        xx, xu, uu = cov[:, :8, :8], cov[:, :8, 8:], cov[:, 8:, 8:]
        beta = np.linalg.solve(xx + np.eye(8)*ridge, xu) if coupled else np.zeros_like(xu)
        bias = center[:, 8:] - (center[:, None, :8] @ beta)[:, 0]
        # Actual covariance of residuals for the regularized solution.
        cross = beta.transpose(0, 2, 1) @ xu
        residual = uu - cross - cross.transpose(0, 2, 1) + beta.transpose(0, 2, 1) @ xx @ beta
        residual = .5*(residual + residual.transpose(0, 2, 1))
        L = np.linalg.cholesky(residual + 1.e-10*np.eye(3))
        material[batch] = np.column_stack((m[:, -3:], bias, beta.reshape(len(m), 24),
                                           L[:, [0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]]))
    del moments
    if projection is not None:
        project_intercepts(batches, dims, keys, material, projection)
    return keys, parameters, material


def project_intercepts(batches, dims, keys, material, penalty):
    """Fit the intercept through the actual trilinear reconstruction.

    Freeze the local geometry regressions. Two thin faces can contribute to
    the same node. A second, forward-interpolated least-squares solve removes
    the extra blur of splatting and interpolating the intercept twice.
    """
    require(penalty > 0., "Projection regularization must be positive")
    coeff = material[:, 6:30].astype(float)

    def observations_by_node():
        for pos, area, features, rgb in batches():
            if not len(pos):
                continue
            ids, basis = corners(pos, dims)
            weights = basis.prod(2)
            rows, cols = np.nonzero((weights > 0.) & (area[:, None] > 0.))
            touched, local = np.unique(ids[rows, cols], return_inverse=True)
            indices = np.searchsorted(keys, touched)
            S = sparse.csr_matrix((weights[rows, cols], (rows, local)), (len(pos), len(indices)))
            predicted = np.einsum("nf,nfc->nc", features, (S @ coeff[indices]).reshape(-1, 8, 3))
            a = np.clip(rgb, 1.e-5, 1.-1.e-5)
            yield indices, S, S.T.multiply(area).tocsr(), np.log(a/(1.-a)) - predicted

    # Only 27 neighbouring nodes can share a trilinear basis. Store a stencil
    # on occupied nodes to avoid assembling a dense normal matrix.
    nx, ny, _ = dims
    offsets = np.array([x + nx*(y+ny*z) for z in (-1,0,1) for y in (-1,0,1) for x in (-1,0,1)])
    stencil = np.zeros((len(keys), len(offsets)))
    rhs = np.zeros((len(keys), 3))
    for ids, S, W, y in observations_by_node():
        rhs[ids] += W @ y
        block = (W @ S).tocoo()
        i, j = ids[block.row], ids[block.col]
        stencil[i, np.searchsorted(offsets, keys[j]-keys[i])] += block.data
    mass = stencil.sum(1)
    require(np.all(mass > 0.), "Missing material support in the trilinear projection")
    i, j = np.nonzero(stencil)
    M = sparse.csr_matrix((stencil[i, j], (i, np.searchsorted(keys, keys[i]+offsets[j]))),
                          (len(keys), len(keys)))
    # Symmetric mass scaling gives eigenvalues in [penalty, 1+penalty].
    scale = 1./np.sqrt(mass)
    A = M.multiply(scale[:, None]).multiply(scale).tocsr() + penalty*sparse.eye(len(keys))
    rhs = (rhs + penalty * mass[:, None] * material[:, 3:6]) * scale[:, None]
    for ch in range(3):
        sol, info = sparse.linalg.cg(A, rhs[:, ch], x0=material[:, 3+ch]/scale, rtol=1.e-7, maxiter=256)
        require(info == 0, "The joint trilinear intercept solve did not converge")
        material[:, 3+ch] = sol * scale

    # Measure unexplained noise after the spatial fit. A front/back colour
    # difference explained by interpolation must not be injected a second time.
    second = np.zeros((len(keys), 9))
    first = np.zeros_like(rhs)
    for ids, S, W, y in observations_by_node():
        r = y - S @ material[ids, 3:6]
        first[ids] += W @ r
        second[ids] += W @ (r[:, :, None]*r[:, None, :]).reshape(-1, 9)
    first /= mass[:, None]
    cov = second.reshape(-1, 3, 3) / mass[:, None, None] - first[:, :, None]*first[:, None, :]
    L = np.linalg.cholesky(cov + 1.e-10*np.eye(3))
    material[:, 30:36] = L[:, [0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]]


def coordinates(ids, shape):
    z, y, x = np.unravel_index(ids, shape)
    return np.column_stack((x, y, z))


def directory(active, inside):
    """Page masks and ascending node IDs. Padding bits always stay zero."""
    pad = [(0, -n % 4) for n in active.shape]
    nz, ny, nx = [(n+3)//4 for n in active.shape]

    def words(mask):
        blocks = np.pad(mask, pad).reshape(nz, 4, ny, 4, nx, 4)
        bits = blocks.transpose(0, 2, 4, 1, 3, 5).reshape(-1, 64)
        return np.packbits(bits, axis=1, bitorder="little").view("<u4")

    pages = np.empty((nz*ny*nx, 5), "<u4")
    pages[:, 1:3] = words(active)
    pages[:, 3:] = words(inside & ~active)
    ids = np.flatnonzero(active)
    z, y, x = np.unravel_index(ids, active.shape)
    page = x//4 + nx*(y//4 + ny*(z//4))
    slot = x%4 + 4*(y%4 + 4*(z%4))
    counts = np.bincount(page, minlength=len(pages))
    pages[:, 0] = np.cumsum(counts) - counts
    return pages, ids[np.argsort(page*64 + slot)]


def precision_matrix(p):
    return p[:, [0,3,4,3,1,5,4,5,2]].reshape(-1, 3, 3)


def write_grid(path, origin, h, mean, fit, *, band=4., binary=BIN, ground=None):
    """Keep all corners of all potentially intersected cells, with one shared page rank.

    Surface-supported records extend to halo nodes by nearest supported XYZ node.
    Background signs remain available on both sides of a closed boundary.
    """
    mean = np.ascontiguousarray(mean, dtype="<f4")
    origin = np.asarray(origin, dtype=np.float32)
    keys, params, rgb = fit
    require(0. < band < np.inf and 0. < h < np.inf and np.all(np.isfinite(origin)) and
            mean.ndim == 3 and min(mean.shape) > 1 and np.isfinite(mean).all(), "Invalid domain or mean")
    require(len(keys) and 0 <= keys[0] and keys[-1] < mean.size and np.all(np.diff(keys)>0) and
            params.shape == (len(keys), 14) and rgb.shape == (len(keys), 36), "Invalid parameter table")
    params, rgb = np.asarray(params, "<f4"), np.asarray(rgb, "<f2")
    # A signed long loading leaves the variance unchanged. Its sign must be
    # preserved across nodes when the same white source drives a whole flight.
    require(np.isfinite(params).all() and np.isfinite(rgb).all() and (params[:, 0] > 1.001e-12).all()
            and np.all(np.abs(params[:, 1]) <= np.pi/2), "Unrepresentable GPIS parameters")
    # Derive conservative bounds *after* FP32 quantization, with outward slack.
    minima = []
    ell_max = 0.
    for q in (params[:, 2:8], params[:, 8:14]):
        lam = np.linalg.eigvalsh(precision_matrix(q).astype(np.float64))
        require(np.all(lam > 0.), "Non-positive kernel precision after quantization")
        minima.append(.999 / np.sqrt(lam[:, -1]))
        ell_max = max(ell_max, 1.001 / np.sqrt(lam[:, 0].min()))
    ell = np.column_stack(minima)
    low = ell.min(0)
    inside = mean < 0.
    tree = cKDTree(coordinates(keys, mean.shape))

    def nearest(ids):
        result = np.empty(len(ids), np.int64)
        for first in range(0, len(ids), CHUNK):
            batch = slice(first, first+CHUNK)
            result[batch] = tree.query(coordinates(ids[batch], mean.shape))[1]
        return result

    # A cell is retained if any corner is in-band, or its eight signs disagree.
    # Otherwise trilinearity of both mu and sigma preserves the strict band.
    candidates = np.flatnonzero(np.abs(mean) <= (band + 1.e-4)*params[:, 0].max())
    shell = np.zeros_like(inside)
    shell.flat[candidates] = np.abs(mean.ravel()[candidates]) <= (band + 1.e-4)*params[nearest(candidates), 0]
    active = ndimage.maximum_filter(shell, size=3)
    active |= ndimage.maximum_filter(inside, size=3) != ndimage.minimum_filter(inside, size=3)
    active.flat[keys] = True
    count = np.count_nonzero(active)
    require(count*72 <= 0xffffffff and np.prod((np.array(mean.shape)+3)//4)*20 <= 0xffffffff,
            "Sparse buffer exceeds the 32-bit renderer limit")
    pages, ids = directory(active, inside)
    mapping = nearest(ids)
    p = params[mapping]
    geo = np.column_stack((mean.ravel()[ids], p[:, :2], ell.min(1)[mapping],
                           p[:, 2:6], p[:, 8:12], p[:, 6:8], p[:, 12:14])).astype("<f4")
    fallback = rgb[:, :3].astype(float).mean(0)
    bg_sigma = np.median(params[:, 0])
    if ground is None:
        ground = origin[1] - h
    dll = ct.CDLL(str(binary / ("blosc.dll" if os.name == "nt" else "libblosc.so")))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after every frame has been written and closed.
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / path.name
        with tmp.open("wb") as stream:
            stream.write(FILE.pack(b"JGP1", 1, ground))
            stream.write(OBJECT.pack(*(mean.shape[::-1]*3), *origin, h, low.min(), ell_max, *fallback, 1., 0., 0))
            stream.write(JOINT.pack(count, band, bg_sigma, *low))
            compress(stream, pages, dll)
            compress(stream, geo, dll)
            compress(stream, rgb[mapping], dll)
        tmp.replace(path)
    return dict(file=path.name, shape=list(mean.shape[::-1]), spacing=float(h), band=band,
                supported_nodes=len(keys), active=count, nodes=mean.size, fraction=count/mean.size,
                min_lengths=low.tolist(), max_length=float(ell_max), sigma_range=[float(p[:,0].min()),float(p[:,0].max())],
                bytes=path.stat().st_size, gpu_parameter_bytes=pages.nbytes + 136*count, dense_parameter_bytes=136*mean.size)


def project(fine, n):
    """Low pass a fine, signed world-distance grid, preserving the two domain endpoints."""
    if len(fine) == n:
        return fine
    ratio = (len(fine)-1)/(n-1)
    smooth = ndimage.gaussian_filter(fine, .35*np.sqrt(ratio*ratio - 1.), mode="nearest")
    return ndimage.zoom(smooth, n/len(fine), order=1, prefilter=False)


def bake(path, observations_path, resolution, *, band=4., binary=BIN, ridge=0.0005, coupled=True):
    origin, fine_spacing, fine, samples = observations(observations_path)
    require(3 <= resolution < len(fine), "Joint grid resolution must be in [3, fine resolution)")
    world_size = fine_spacing * (len(fine)-1)
    h = world_size / (resolution-1)
    mid_n = min(2*resolution-1, len(fine))
    mid_h = world_size / (mid_n-1)
    mean = project(fine, resolution)
    mid = project(fine, mid_n)

    def batches():
        for start in range(0, len(samples), 32768):
            batch = np.asarray(samples[start:start+32768], np.float64)
            rel = batch[:, :3] - origin
            coarse = evaluate(mean, rel/h, h)
            intermediate = evaluate(mid, rel/mid_h, mid_h)
            # f_fine is zero at every sample. Preserve both the value and the
            # derivative of the total residual before estimating either kernel.
            short = np.column_stack((np.zeros(len(batch)), batch[:, 3:6])) - intermediate
            long = intermediate - coarse
            short[:, 0] /= h
            long[:, 0] /= h
            yield rel/h, batch[:, 9], np.column_stack((short, long)), batch[:, 6:9]

    fit = fit_nodes(batches, mean.shape[::-1], h, ridge=ridge, coupled=coupled)
    stats = write_grid(path, origin, h, mean, fit, band=band, binary=binary)
    stats.update(fine=len(fine), intermediate=mid_n, surface_samples=len(samples), ridge=ridge)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Closed textured mesh or an existing JSM1 sample file")
    parser.add_argument("output", type=Path, help="JGP1 .gpis asset")
    parser.add_argument("-r", "--resolution", type=int, required=True, help="Number of nodes on each axis")
    parser.add_argument("--lod", type=int, nargs="+", default=[], help="Additional coarser node resolutions")
    parser.add_argument("--fine-resolution", type=int, help="Fine mesh SDF size, default 2*N-1")
    parser.add_argument("--samples-per-cell", type=int, default=32)
    parser.add_argument("--padding-fraction", type=float, default=.08)
    parser.add_argument("--albedo", type=Path)
    parser.add_argument("--band", type=float, default=4., help="Retain this many sigmas, including all boundary cells")
    parser.add_argument("--ridge", type=float, default=.0005)
    parser.add_argument("--independent", action="store_true",
                        help="Refit position-only RGB with the same geometry and trilinear projection.")
    parser.add_argument("--binary", type=Path, default=BIN)
    args = parser.parse_args()
    n = args.resolution
    fine = 2*n-1 if args.fine_resolution is None else args.fine_resolution
    require(n >= 3 and fine > n and all(3 <= k < n for k in args.lod), "Use 3 <= LOD < resolution < fine")
    require(0. < args.band < np.inf and 0. < args.ridge < np.inf, "Use finite positive band and ridge values")
    require(args.samples_per_cell > 0 and 0. <= args.padding_fraction < np.inf,
            "Use positive sample count and finite nonnegative padding")
    require(args.output.suffix.lower() == ".gpis" and args.input.resolve() != args.output.resolve(),
            "Specify a separate .gpis output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as td:
        src = args.input
        if src.suffix.lower() != ".jsm":
            src = Path(td) / "observations.jsm"
            extract(args.input, src, fine, n-1, args.samples_per_cell, args.padding_fraction, args.albedo, args.binary)
        else:
            require(args.albedo is None and args.fine_resolution is None, "A .jsm already contains its fine SDF and albedo")
        for level in [n, *dict.fromkeys(args.lod)]:
            path = args.output if level == n else args.output.with_name(f"{args.output.stem}-{level}.gpis")
            stats = bake(path, src, level, band=args.band, binary=args.binary, ridge=args.ridge,
                         coupled=not args.independent)
            print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
