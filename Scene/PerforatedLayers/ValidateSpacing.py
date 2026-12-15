"""Fixed-field cross-spacing test for the aligned two-plate scene.

With the Falcor Release Python environment, from the repository root:
    python -B Scene/PerforatedLayers/ValidateSpacing.py
    python -B Scene/PerforatedLayers/AnalyzeSpacing.py
Requires the visibility-fit Joint.vdb and its volume-acf/fft64.vdb initializer.
All .vdb variants are temporary, only the lattice spacing metadata changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path
import subprocess
from tempfile import TemporaryDirectory

import falcor as f
import numpy as np

import ValidateMultiscaleACF as acf
from SubpixelReference import camera_directions
from ValidateACFSplit import profile


SIZE = 64
SAMPLES = {0: 512, 15: 256, 30: 256}
BATCH = acf.BATCHES
HERE = Path(__file__).resolve().parent
BASE = acf.ROOT / 'build/PerforatedLayers'
CHANNELS = ['rear', 'through', 'nx', 'ny', 'nz', 'tilt_deg', 'sin2_tilt']


def bind(app, gp, path, fine, deg, seed=acf.SEED):
    a = np.deg2rad(deg)
    cam = app.scene.camera
    cam.position = f.float3(float(acf.CAMERA_Z*np.sin(a)), 0, float(acf.CAMERA_Z*np.cos(a)))
    cam.target = f.float3(0, 0, 0)
    cam.up = f.float3(0, 1, 0)
    gp.set_properties(dict(sdfFile=str(path), sdfLOD='fine' if fine else 'filtered', seed=seed))
    if Path(gp.properties['sdfFile']).resolve() != path:
        raise RuntimeError(f"Failed to select {path}")


def sample(app, graph, deg, spp, seed=acf.SEED):
    a = np.deg2rad(deg)
    bs = spp // BATCH
    samples = np.empty((BATCH, SIZE, SIZE, len(CHANNELS)), np.float64)
    rgba = np.empty((bs, SIZE, SIZE, 4), np.float32)
    for b in range(BATCH):
        seeds = np.arange(seed + b*bs, seed + (b+1)*bs)
        d = camera_directions(SIZE, SIZE, acf.FOCAL, seeds, acf.FRAME_HEIGHT)
        dz = np.cos(a)*d[..., 2] - np.sin(a)*d[..., 0]
        for frame in rgba:
            app.frame()
            frame[:] = graph.get_output('GPIS.color').to_numpy().reshape(SIZE, SIZE, 4)
        depth, normals = rgba[..., 3], rgba[..., :3]
        hit = depth >= 0
        if not (np.isfinite(rgba).all() and hit.any() and (~hit).any()
                and np.allclose(np.sum(normals**2, axis=-1), hit, atol=2e-5)):
            raise RuntimeError("Expected signed unit normals and distance, with zero normal on misses")
        rear = hit & (acf.CAMERA_Z*np.cos(a) + depth*dz < acf.SPLIT)
        cos = np.clip(np.abs(normals[..., 2]), 0., 1.)
        samples[b, ..., 0] = rear.mean(0)
        samples[b, ..., 1] = (~hit).mean(0)
        samples[b, ..., 2:5] = normals.mean(0, dtype=np.float64)
        samples[b, ..., 5] = (hit*np.degrees(np.arccos(cos))).mean(0, dtype=np.float64)
        samples[b, ..., 6] = (hit*(1.-cos**2)).mean(0, dtype=np.float64)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--joint', type=Path, default=BASE / 'visibility-fit/Joint.vdb')
    parser.add_argument('--fft', type=Path, default=BASE / 'volume-acf/fft64.vdb')
    parser.add_argument('--out', type=Path, default=BASE / 'spacing-generalization')
    parser.add_argument('--frames', type=int, default=20, help='GPU timing frames per sweep and view')
    parser.add_argument('--multiplier', type=int, default=1, help='Positive integer multiplier for all SPP counts')
    parser.add_argument('--check-drift', action='store_true',
                        help='Repeat selected Joint steps with a disjoint seed range at 2048 spp after the main run')
    parser.add_argument('--resume', action='store_true',
                        help='Reuse completed captures in this folder with the same assets and settings. '
                             'Use only with an unchanged GPU, renderer, camera and sampling code.')
    args = parser.parse_args()
    if min(args.frames, args.multiplier) < 1:
        parser.error('Frames and multiplier must be positive.')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = {'Joint': args.joint.resolve(strict=True), 'FFT': args.fft.resolve(strict=True)}
    compile_baker = run_path(str(acf.ROOT / 'Scene/TungstenGPIS/Bake.py'))['compile_baker']
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        exe = compile_baker(work, HERE / 'SpacingVariants.cpp', 'SpacingVariants.exe')
        fields = {'Fine': sources['Joint']}
        metadata = {}
        for label, source in sources.items():
            folder = work / label
            subprocess.run([exe, source, folder], check=True)
            meta = json.loads((folder/'spacing.json').read_text())
            metadata[label] = dict(meta, source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            for key, step in sorted(meta['steps'].items(), key=lambda v: v[1]):
                fields[label+'-'+key] = folder / (key+'.vdb')
        for key in ('stored_min', 'actual_min', 'original_render_spacing', 'steps'):
            if metadata['FFT'][key] != metadata['Joint'][key]:
                raise RuntimeError(f'Incompatible steps at {key}')
        manifest = dict(fields=metadata, spp={k: v*args.multiplier for k,v in SAMPLES.items()},
                        seed=acf.SEED, channels=CHANNELS, batches=BATCH, size=SIZE, roi=[9,55],
                        split_z=acf.SPLIT, timing_frames_per_sweep=args.frames)
        if args.check_drift:
            if json.loads((out/'run.json').read_text()) != json.loads(json.dumps(manifest)):
                raise RuntimeError('Run the main study first using identical settings')
            return render(fields, out, manifest, {}, check=True)
        timings = {}
        if args.resume and (out/'timing.json').exists():
            old = json.loads((out/'run.json').read_text())
            for label, previous in old['fields'].items():
                for key, step in previous['steps'].items():
                    if metadata[label]['steps'].get(key) != step:
                        raise RuntimeError(f'Changed spacing for {key}')
                previous['steps'] = metadata[label]['steps']
            if old != json.loads(json.dumps(manifest)):
                raise RuntimeError('Cannot resume with different assets or capture settings')
            timings = {int(d): v for d, v in json.loads((out/'timing.json').read_text()).items()}
        elif (out/'timing.json').exists():
            (out/'timing.json').unlink()
        (out/'run.json').write_text(json.dumps(manifest, indent=2))
        render(fields, out, manifest, timings)


def render(fields, out, manifest, timings, check=False):
    app = f.Testbed(width=SIZE, height=SIZE, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(acf.SCENE / 'PerforatedLayers.pyscene')
    app.scene.camera.aspectRatio = 1.
    graph = app.create_render_graph("SpacingStudy")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", dict(
        sdfFile=str(fields['Fine']), sdfLOD='fine', sdfDirectionalKernel=True, sdfGroundEnabled=False,
        multiscaleACF=False, sdfMaterialMode='coupled', sdfPrimaryNormals=True, sdfPrimaryDistance=True))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    if check:
        from AnalyzeSpacing import compare
        seed = acf.SEED + max(manifest['spp'].values()) + 12345
        spp = 2048
        test = dict(seed=seed, spp=spp, fields=manifest['fields'], views={})
        lo, hi = manifest['roi']
        for deg in SAMPLES:
            group = test['views'][deg] = {}
            for key in ('proxy', 'actual50', 'actual100', 'actual150', 'actual200', 'actual300'):
                bind(app, gp, fields['Joint-'+key], False, deg, seed)
                x = sample(app, graph, deg, spp, seed)[:, lo:hi, lo:hi]
                if key == 'proxy':
                    ref = x
                else:
                    group[key] = compare(x, ref)
                    d = group[key]['delta']
                    print(deg, key, d['through'], d['tilt'], flush=True)
        (out/'drift.json').write_text(json.dumps(test, indent=2, allow_nan=False))
        return
    frames = manifest['timing_frames_per_sweep']
    rng = np.random.default_rng(8743)
    for deg, spp in manifest['spp'].items():
        complete = timings.setdefault(deg, {})
        order = [k for k in fields if k not in complete or not (out/f'{k}-{deg}.npy').exists()]
        rng.shuffle(order)
        for name in order:
            bind(app, gp, fields[name], name=='Fine', deg)
            result = sample(app, graph, deg, spp)
            np.save(out/f'{name}-{deg}.npy', result)
            timing = profile(app, gp, frames)
            timings[deg][name] = [timing]
            r, t = result[:, 9:55, 9:55, :2].mean((0,1,2))
            print(f'{deg:2d} {name:18s} rear={r:.7f} T={t:.7f} {timing["median_ms"]:.3f} ms', flush=True)
        # The timing-only pass reverses the order to reduce clock/temperature bias.
        for name in reversed(order):
            bind(app, gp, fields[name], name=='Fine', deg)
            timings[deg][name].append(profile(app, gp, frames))
        (out/'timing.json').write_text(json.dumps(timings, indent=2))
        print(f'Completed {deg} degrees', flush=True)


if __name__ == '__main__':
    main()
