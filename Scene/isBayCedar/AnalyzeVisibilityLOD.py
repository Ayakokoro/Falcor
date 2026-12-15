"""Analyze native Bay Cedar render buffers and write an offline report using NumPy only."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from ReportVisibilityFit import png


OUT = Path(__file__).resolve().parents[2]/'build/isBayCedar/visibility-lod'


def rms(x):
    return float(np.sqrt(np.square(x).mean()))


def spatial_contrast(x, batched=False):
    """RMS of first differences of coverage. Remove the GPIS sample-mean variance."""
    powers = []
    for axis in (-2,-1):
        d = np.diff(x, axis=axis)
        if batched:
            powers.append(np.square(d.mean(0)).mean() - d.var(0,ddof=1).mean()/len(x))
        else:
            powers.append(np.square(d).mean())
    return float(np.sqrt(max(0.,np.mean(powers))))


def compare(batches, ref):
    delta = batches.mean(0)-ref
    # This removes the bias due to GPIS noise only. The reference stays fixed.
    noise = batches.var(0,ddof=1).mean()/len(batches)
    return dict(mae=float(np.abs(delta).mean()), rmse=rms(delta),
                gpis_noise_mse=float(noise),
                mse_less_gpis_noise=float(np.square(delta).mean()-noise))


def visual(rgb, mask, ref=None):
    # Same display transform on the three linear buffers. No rescaling before comparison.
    y = np.maximum(rgb,0.)
    images = dict(lit=png((y/(1+y))**(1/2.2)), mask=png(np.repeat(mask[...,None],3,axis=-1)))
    if ref is not None:
        delta = (mask-ref[...,3])[...,None]
        images['coverage_error'] = png(.035+4.*(np.maximum(delta,0)*[.05,.68,.89]
                                               +np.maximum(-delta,0)*[.96,.38,.03]))
        e = np.abs(rgb-ref[...,:3]).mean(-1,keepdims=True)
        images['lit_error'] = png(.03+e*[7.,4.,1.])
    return images


def reference(out, key, shape):
    with np.load(out/(key+'-pt.npz')) as src:
        offsets = src['offsets']
        refs = {k:src[k] for k in ('tent','box')}
    if offsets.shape != (shape['samples'],2) or np.abs(offsets).max() > .501:
        raise ValueError('Invalid reference jitter')
    for name, a in refs.items():
        if a.shape != (shape['height'],shape['width'],4) or not np.isfinite(a).all():
            raise ValueError(f'Invalid {key} {name} reference')
    return refs


def gpis(out,key,label,mode,shape):
    data=np.load(out/f'{key}-{label}-{mode}.npy').astype(np.float64)
    tail = (3,) if mode=='lit' else ()
    if data.shape!=(8,shape['height'],shape['width'])+tail or not np.isfinite(data).all():
        raise ValueError(f'Invalid {key} {label} {mode} data')
    return data


def collect(out):
    configs = [json.loads((out/f'{k}.json').read_text()) for k in ('pt','coverage','lit')]
    if not configs[0]==configs[1]==configs[2]:
        raise ValueError('Projection or sample count mismatch')
    cases, images = {}, {}
    for key, config in configs[0].items():
        n = int(key.split('-')[0])
        if abs(config['voxel_in_pixels']-1)>.025:
            raise ValueError('Unmatched level')
        refs = reference(out,key,config)
        labels = ['prior','fitted']+(['fine'] if n==196 else [])
        buffers = {k: (gpis(out,key,k,'lit',config),gpis(out,key,k,'coverage',config)) for k in labels}
        if n==385:
            # A compact, filter-matched PT / prior / fitted plate for each view.
            panels = [refs['tent'][...,:3], *(buffers[k][0].mean(0) for k in labels)]
            gap = np.ones((config['height'], 2, 3))
            row = np.maximum(np.concatenate((panels[0],gap,panels[1],gap,panels[2]),axis=1),0.)
            pixels = (row/(1+row))**(1/2.2)
            if key.endswith('-detail'):
                pixels = np.repeat(np.repeat(pixels,5,axis=0),5,axis=1)
            (out/f'{key}-compare.png').write_bytes(base64.b64decode(png(pixels).split(',')[1]))
        cases[key] = dict(config=config)
        images[key] = {}
        for filt, ref in refs.items():
            mask = ref[...,3]
            base = dict(coverage=float(mask.mean()), contrast=spatial_contrast(mask))
            group = cases[key][filt] = dict(pt=base)
            frames = images[key][filt] = dict(pt=visual(ref[...,:3],mask))
            for label, (rgb,m) in buffers.items():
                c = spatial_contrast(m,batched=True)
                group[label] = dict(coverage=float(m.mean()), coverage_bias=float(m.mean()-mask.mean()),
                                    contrast=c, relative_contrast=c/base['contrast'],
                                    rgb=compare(rgb,ref[...,:3]),mask=compare(m,mask))
                frames[label] = visual(rgb.mean(0),m.mean(0),ref)
            for metric in ('mask','rgb'):
                a,b = group['prior'][metric],group['fitted'][metric]
                b['mae_reduction'] = 1-b['mae']/a['mae']
            print(key, filt, 'coverage: ref, prior, fitted', *[round(group[k]['coverage'],6) for k in ('pt','prior','fitted')])
            for label in labels:
                row = group[label]
                print(f"  {label:6s} | MAE RGB {row['rgb']['mae']:.6f} coverage {row['mask']['mae']:.6f}"
                      f" | RMSE RGB {row['rgb']['rmse']:.6f} coverage {row['mask']['rmse']:.6f}"
                      f" | coverage contrast {row['relative_contrast']:.1%}")
        if n==196:
            a,b = buffers['fitted'],buffers['fine']
            cases[key]['direct_lod_mae'] = {k:float(np.abs(x.mean(0)-y.mean(0)).mean())
                                            for k,x,y in zip(('rgb','mask'),a,b)}
    return cases, images


def analyze(out):
    cases, images = collect(out)
    if all((out/'check'/f'{k}.json').exists() for k in ('pt','lit','coverage')):
        checks, pictures = collect(out/'check')
        for key, check in checks.items():
            if any(v != cases[key]['config'][k] for k,v in check['config'].items() if k!='samples'):
                raise ValueError('Projection changed in detail check')
            cases[key+'-check'] = check
            images[key+'-check'] = pictures[key]
    (out/'metrics.json').write_text(json.dumps(cases,indent=2,allow_nan=False),encoding='utf-8')
    template = Path(__file__).with_name('VisibilityLOD.html').read_text(encoding='utf-8')
    payload = json.dumps([cases,images],separators=(',',':'),allow_nan=False)
    (out/'report.html').write_text(template.replace('/*DATA*/null',payload),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    analyze(parser.parse_args().out)
