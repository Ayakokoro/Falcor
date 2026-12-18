"""Compare M1 six-shrub linear captures, with the local FLIP command and its pixel API.

PowerShell, from the repository root
    & "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" captures/moana-joint/report/evaluate.py
Add --check-previous to verify the analysis on the earlier 512 spp controls only.
"""
import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import flip_evaluator
import numpy as np
import OpenEXR
from PIL import Image

SCRIPT = Path(__file__).resolve().parent
HERE = SCRIPT if SCRIPT.name == 'report' else SCRIPT.parents[2]/'captures/moana-joint/report'
ROOT = HERE.parent
OLD = ROOT.parent / 'moana-shrub-512'
LUMA = np.array([.2126, .7152, .0722])
LIGHTS = ('normal', 'front', 'side', 'back')
MODES = ('off', 'ratio', 'raw', 'exp', 'shared')
SPP = 512
PPD = 67
HEIGHT, WIDTH = 96, 128
LEFT, TOP = 736, 352
CLI = os.getenv('MOANA_FLIP') or str(Path(sys.executable).parent / 'Scripts' / 'flip.exe')
RUN = ROOT / os.getenv('JOINT_RUN', 'timed')
if not Path(CLI).exists():
    CLI = shutil.which('flip.exe') or str(Path.home() / 'AppData/Local/Python/pythoncore-3.14-64/Scripts/flip.exe')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_exr(path):
    f = OpenEXR.File(str(path))
    h = f.header()
    np.testing.assert_array_equal(h['dataWindow'], [[LEFT, TOP], [LEFT + WIDTH-1, TOP + HEIGHT-1]])
    np.testing.assert_array_equal(h['displayWindow'], [[0, 0], [1279, 539]])
    assert h['samplesPerPixel'] == SPP, path
    return f.channels()['RGB'].pixels.astype(float), h


def file_info(path, seconds, samples):
    return {
        'file': os.path.relpath(path, HERE).replace('\\', '/'),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'samples': int(samples),
        'seconds': None if seconds is None else float(seconds),
    }


def build_masks():
    control, h = read_exr(OLD / 'cluster-pb-black.exr')
    y, x = np.indices((HEIGHT, WIDTH))
    y += TOP
    x += LEFT
    first = (abs(x-795) <= 3) & (abs(y-420) <= 3)
    second = (abs(x-815) <= 3) & (abs(y-392) <= 3)
    # Fixed before measuring any test. Keep the spatial context even outside
    # the mask when calculating FLIP. A radiance mask is not a geometry ID.
    shrubs = (control @ LUMA) > .005
    assert shrubs.sum() == 194 and (first | second).sum() == 98
    return {
        'centers': first | second, 'shrubs': shrubs, 'first': first, 'second': second,
        'frame': np.ones_like(first),
    }, h


def display(rgb):
    v = np.clip(rgb, 0, 1)
    s = np.where(v <= .0031308, 12.92*v, 1.055*v**(1/2.4)-.055)
    return np.uint8(np.rint(s * 255))


def measure(source, ref, mask, errors):
    a, b = source[mask], ref[mask]
    y, ry = a @ LUMA, b @ LUMA
    return {
        'y': float(y.mean()),
        'diff_pct': float(100*(y.mean()/ry.mean()-1)) if ry.mean() > 1.e-10 else None,
        'mae': float(np.abs(y-ry).mean()),
        'rgb_mae': float(np.abs(a-b).mean()),
        'rgb': a.mean(0).tolist(),
        'flip': float(errors[mask].mean(dtype=float)),
    }


def run_flip(folder, modes):
    # The CSV writer appends, so always start with a fresh local table.
    table = folder / 'flip.csv'
    table.write_bytes(b'')
    args = [str(CLI), '-r', 'pbrt.png', '-t', *[k+'.png' for k in modes],
            '-ppd', str(PPD), '-c', table.name]
    run = subprocess.run(args, cwd=folder, text=True, capture_output=True)
    (folder/'flip.log').write_text(subprocess.list2cmdline(args)+'\n'+run.stdout+'\n'+run.stderr,
                                  encoding='utf-8')
    if run.returncode:
        raise RuntimeError(f"FLIP exited with {run.returncode}. Inspect {folder/'flip.log'}")
    with table.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [r['Test'] for r in rows] == [k+'.png' for k in modes]
    for k, r in zip(modes, rows):
        assert r['Reference'] == 'pbrt.png'
        # flip.exe exports a visual map and a pooled mean only. Re-evaluate
        # the same 8-bit files with its library to avoid error-map quantization.
        errors, avg, info = flip_evaluator.evaluate(
            str(folder/'pbrt.png'), str(folder/r['Test']), 'LDR',
            applyMagma=False, parameters={'ppd': float(PPD)})
        assert abs(info['ppd']-PPD) < 1e-6
        errors = errors.reshape(HEIGHT, WIDTH)
        pooled = float(r['Mean'])
        np.testing.assert_allclose([errors.mean(dtype=float), avg], pooled, atol=2e-6, rtol=0)
        assert np.isfinite(errors).all()
        yield k, errors, pooled, folder / f'flip.pbrt.{k}.{PPD}ppd.ldr.png'


def export_preview(path):
    return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode('ascii')


def capture(light, mode, check):
    if mode == 'pbrt':
        path = OLD/'cluster-pb-normal.exr' if light == 'normal' else ROOT/'light'/f'pbrt-{light}.exr'
        image, h = read_exr(path)
        return image, file_info(path, h.get('renderTimeSeconds'), h['samplesPerPixel']), h
    if check:
        path = OLD / f'f-cluster-normal-mode{2 if mode == "off" else 3}.npy'
        seconds, samples = None, SPP
    else:
        path = RUN / f'{light}-{mode}.npy'
        t = read_json(path.with_suffix('.json'))
        seconds, samples = t['seconds'], t['samples']
        assert len(t['round_seconds']) == 5
        np.testing.assert_allclose(seconds, np.median(t['round_seconds']))
        assert seconds > 0 and samples == SPP, path
    image = np.load(path, allow_pickle=False)[..., :3].astype(float)
    entry = file_info(path, seconds, samples)
    if not check:
        assert t.get('light',light) == light and t.get('mode',mode) == mode
        assert t.get('crop',[LEFT, TOP, WIDTH, HEIGHT]) == [LEFT, TOP, WIDTH, HEIGHT]
        entry['capture'] = t
    return image, entry, None


def build(check):
    lights = ('normal',) if check else LIGHTS
    modes = ('off', 'ratio') if check else MODES
    if not check and all((RUN/f'{light}-mask.json').is_file() for light in lights):
        modes = ('off', 'mask', *MODES[1:])
    out = HERE / 'validation' if check else HERE
    out.mkdir(exist_ok=True)
    masks, camera = build_masks()
    meta = {
        'camera': 'M1', 'projection': [1280, 540], 'crop': [LEFT, TOP, WIDTH, HEIGHT],
        'mask_control': file_info(OLD/'cluster-pb-black.exr', camera['renderTimeSeconds'], SPP),
        'mask_rule': 'PBRT original light black ground Y > 0.005, reused for each light and mode',
        'centers': [[795,420],[815,392]], 'region_counts': {k:int(m.sum()) for k,m in masks.items()},
        'spp': SPP, 'luma': LUMA.tolist(), 'exposure_ev': 0,
        'flip': {'command': str(CLI), 'ppd': PPD, 'encoding': 'sRGB PNG 8 bit, LDR, 0 EV',
                 'verification': 'Mean of complete 128x96 pixel map verified against CLI within 2e-6 before ROI reduction.'},
        'timing': {'pbrt': 'EXR renderTimeSeconds', 'falcor': 'Median of five synchronized captures, seconds per 512 spp crop.'},
        'previous_controls_only': check
    }
    if not check:
        parameters = read_json(ROOT/'light'/'lights.json')
        meta.update(angles_deg=parameters['angles_deg'], directions=parameters['directions'])
        meta['bvh'] = read_json(ROOT/'bake'/'verified.json')
        meta['near'] = read_json(ROOT/'fit'/'near.json')
    result = {'info': meta, 'lights': {}}
    screens = {}
    for light in lights:
        folder = out / light
        folder.mkdir(exist_ok=True)
        data = result['lights'][light] = {}
        screens[light] = {}
        images = {}
        for key in ('pbrt', *modes):
            a, entry, h = capture(light, key, check)
            assert a.shape == (HEIGHT, WIDTH, 3) and np.isfinite(a).all(), entry['file']
            if h:
                for tag in ('worldToCamera','worldToNDC'):
                    np.testing.assert_allclose(h[tag], camera[tag], rtol=1e-6, atol=1e-6)
            data[key] = entry
            images[key] = a
            path = folder / (key+'.png')
            Image.fromarray(display(a)).save(path)
            screens[light][key] = {'png': export_preview(path)}
        ref = images['pbrt']
        data['pbrt']['regions'] = {k: measure(ref, ref, m, np.zeros(m.shape)) for k,m in masks.items()}
        for key, err, cli, path in run_flip(folder, modes):
            data[key]['cli_frame_flip'] = cli
            data[key]['regions'] = {k: measure(images[key],ref,m,err) for k,m in masks.items()}
            screens[light][key]['error'] = export_preview(path)
        for key in data:
            center = data[key]['regions']['centers']
            shrub = data[key]['regions']['shrubs']
            print(f"{light:6} {key:7} 98px Y {center['y']:.5f} MAE {center['mae']:.5f} FLIP {center['flip']:.5f}"
                  f" | 194px Y {shrub['y']:.5f} MAE {shrub['mae']:.5f} FLIP {shrub['flip']:.5f}")
    if check:
        prior = read_json(OLD/'metrics.json')['test']
        for k, j in zip(('pbrt','off','ratio'), (0,1,3)):
            d = result['lights']['normal'][k]['regions']['centers']
            for field in ('y','mae'):
                np.testing.assert_allclose(d[field], prior[j][field], atol=1e-9)
    (out/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                    encoding='utf-8')
    with (out/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['light','method','region','n','mean_y','diff_percent','y_mae','rgb_mae',
                    'ldr_flip','samples','seconds'])
        for light, data in result['lights'].items():
            for key, entry in data.items():
                for region, d in entry['regions'].items():
                    w.writerow([light,key,region,meta['region_counts'][region], d['y'], d['diff_pct'],
                                d['mae'],d['rgb_mae'],d['flip'],entry['samples'],entry['seconds']])
    pixels = {k: np.flatnonzero(m).tolist() for k,m in masks.items() if k != 'frame'}
    overlay = dict(screens=screens, pixel_ids=pixels)
    page = (SCRIPT/'view.html').read_text(encoding='utf-8')
    page = page.replace('__RESULT__',json.dumps(result,ensure_ascii=False,separators=(',',':')))
    page = page.replace('__GRAPHICS__',json.dumps(overlay,separators=(',',':')))
    (out/'compare.html').write_text(page, encoding='utf-8')
    print(out/'compare.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-previous', action='store_true')
    build(parser.parse_args().check_previous)
