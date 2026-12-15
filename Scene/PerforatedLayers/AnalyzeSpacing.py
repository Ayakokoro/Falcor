"""Analyze ValidateSpacing.py outputs using NumPy. Does not load Falcor or run the GPU."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np


DEFAULT = Path(__file__).resolve().parents[2] / 'build/PerforatedLayers/spacing-generalization'


def grouped(x):
    """Full and delete-one-batch estimates. Singular/nonpositive MSEs stay in the JSON."""
    return np.stack([x.mean(0), *((x.sum(0) - row)/(len(x)-1) for row in x)])


def cross_mse(d):
    """Mean of products of probability errors from DISTINCT batches, by pixel."""
    def estimate(s, sq, n):
        return ((s*s - sq)/(n*(n-1))).mean()
    s, sq = d.sum(0), np.square(d).sum(0)
    return np.array([estimate(s, sq, len(d)),
                     *(estimate(s-v, sq-v*v, len(d)-1) for v in d)])


def estimate(v):
    # Same batch removed from both methods. No assumption that pixels are independent.
    return dict(value=float(v[0]), se=float(np.std(v[1:])*np.sqrt(len(v)-2)))


def stats(x):
    raw = grouped(x.mean(axis=(1, 2)))
    rear, t = raw[:, 0], raw[:, 1]
    return dict(through=t, rear=rear, front=1-t-rear, rear_given_front_pass=rear/(rear+t),
                tilt=raw[:, 5]/(1-t), sin2_tilt=raw[:, 6]/(1-t))


def compare(x, ref):
    dx = x-ref
    d = dx.mean(0)
    r, t = d[..., 0], d[..., 1]
    first = np.stack((-r-t, r, t), axis=-1)
    # Normal vectors are multiplied by the hit indicator, so there is no division by noisy per-pixel coverage.
    n = d[..., 2:5]
    a, b = stats(x), stats(ref)
    return dict(t_rmse=float(np.sqrt(np.mean(t*t))),
                first_tv=float(np.abs(first).sum(-1).mean()*.5),
                first_rmse=float(np.sqrt(np.mean(first**2))),
                t_cross_mse=estimate(cross_mse(dx[..., 1])),
                n_cross_mse=estimate(sum(cross_mse(dx[..., i]) for i in range(2,5))),
                n_rmse=float(np.sqrt((n*n).sum(-1).mean())),
                delta={k:estimate(a[k]-b[k]) for k in a})


def collect(out, config, timings):
    steps = config['fields']['Joint']['steps']
    keys = sorted(steps, key=steps.get)
    names = ['Fine'] + [family+'-'+k for k in keys for family in ('Joint', 'FFT')]
    lo, hi = config['roi']
    size, batches = config['size'], config['batches']
    views, maps = {}, {}
    for deg in config['spp']:
        data = {}
        images = maps[deg] = {}
        for name in names:
            raw = np.load(out/f'{name}-{deg}.npy')
            if (raw.shape != (batches, size, size, 7) or not np.isfinite(raw).all()
                    or np.any(raw[..., :2]<0) or np.any(raw[..., :2].sum(-1)>1)):
                raise ValueError(f'Invalid data for {name} {deg}')
            data[name] = raw[:, lo:hi, lo:hi]
            # Store full-frame rear/through maps as two interleaved little-endian uint16s.
            images[name] = base64.b64encode(np.rint(raw[..., :2].mean(0)*65535).astype('<u2')).decode()
        group = views[deg] = {}
        gt = data['Fine']
        for name, x in data.items():
            sweeps = timings[deg][name]
            if len(sweeps)!=2 or not all(len(s['frames_ms'])==config['timing_frames_per_sweep'] for s in sweeps):
                raise ValueError('Missing GPU timing samples')
            row = group[name] = dict(summary={k:estimate(v) for k,v in stats(x).items()},
                                     ms=float(np.median([s['frames_ms'] for s in sweeps])),
                                     fine=compare(x, gt))
            if name == 'Fine':
                continue
            family, key = name.split('-')
            err = cross_mse((x-gt)[..., 1])
            for control in ('stored25', 'stored50', 'actual50', 'proxy'):
                ref = data[family+'-'+control]
                c = row[control] = compare(x, ref)
                c['delta_t_cross_mse_vs_fine'] = estimate(err - cross_mse((ref-gt)[..., 1]))
            if family == 'Joint':
                fft = data['FFT-'+key]
                row['delta_t_cross_mse_vs_fft'] = estimate(err - cross_mse((fft-gt)[..., 1]))
    # Mean of per-camera RMSEs, consistent with the original visibility-fit study.
    avg = {}
    for name in names:
        rows = [v[name] for v in views.values()]
        avg[name] = dict(ms=float(np.mean([r['ms'] for r in rows])),
                         tilt=float(np.mean([r['summary']['tilt']['value'] for r in rows])))
        for ref in ('fine',) if name=='Fine' else ('fine','stored25','stored50','actual50','proxy'):
            result = {metric:float(np.mean([r[ref][metric] for r in rows]))
                      for metric in ('t_rmse', 'first_tv','first_rmse','n_rmse')}
            for metric in ('t_cross_mse', 'n_cross_mse'):
                result[metric] = float(np.mean([r[ref][metric]['value'] for r in rows]))
            for metric in ('through','rear','rear_given_front_pass','tilt','sin2_tilt'):
                result['max_abs_'+metric] = max(abs(r[ref]['delta'][metric]['value']) for r in rows)
            avg[name][ref] = result
    for key in keys:
        x, fft = avg['Joint-'+key], avg['FFT-'+key]
        x['rmse_reduction'] = 1-x['fine']['t_rmse']/fft['fine']['t_rmse']
        x['speedup_over_actual50'] = avg['Joint-actual50']['ms']/x['ms']
        x['speedup_over_stored50'] = avg['Joint-stored50']['ms']/x['ms']
    return dict(steps=keys, config=config, views=views, average=avg), maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    out = parser.parse_args().out
    config = json.loads((out/'run.json').read_text())
    timings = json.loads((out/'timing.json').read_text())
    metrics, maps = collect(out, config, timings)
    if (out/'drift.json').exists():
        check = json.loads((out/'drift.json').read_text())
        if (check['fields'] == config['fields'] and
                check['seed'] >= config['seed'] + max(config['spp'].values())):
            metrics['check'] = check
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print('step       T_RMSE  FFT_RMSE  gain   firstTV  max_dT_pp  max_dTilt  T_MSE_proxy  ms')
    for key in metrics['steps']:
        x, y = (metrics['average'][family+'-'+key] for family in ('Joint','FFT'))
        z = x['proxy']
        print(f"{key:10s} {x['fine']['t_rmse']:.6f}  {y['fine']['t_rmse']:.6f}  "
              f"{x['rmse_reduction']:.1%} {x['fine']['first_tv']:.5f}   {z['max_abs_through']*100:.4f}    "
              f"{z['max_abs_tilt']:.4f}   {z['t_cross_mse']:+.2e}   {x['ms']:.4f}")
    write_report(out, metrics, maps)


def write_report(out, metrics, maps):
    # Inline the maps so that the report is portable and works without a server.
    html = (Path(__file__).with_name('SpacingReport.html')).read_text(encoding='utf-8')
    payload = json.dumps([metrics, maps], separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    (out/'report.html').write_text(html.replace('/*DATA*/null', payload), encoding='utf-8')


if __name__ == '__main__':
    main()
