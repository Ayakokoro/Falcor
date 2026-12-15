"""Produce controls with the same local variance and mean as a given Cedar fit."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

BASE = Path(__file__).resolve().parents[2]/'build/isBayCedar'


def prepare(source, output, duplicate):
    src, out = source/'fitted', output/'fitted'
    out.mkdir(parents=True,exist_ok=True)
    log = json.loads((source/'fit.json').read_text())
    cfg = log['config']
    cfg.update(name=output.name,kernel_pair=duplicate)
    names = ['mean.f32','sigma.f32']
    if duplicate:
        names.append('precision.f32')
        copyfile(src/'precision.f32',out/'precision2.f32')
    else:
        # The variance-weighted precision is the local second moment of
        # the frozen mixture, not the precision of its finite-lag kernel.
        a,b = [np.memmap(src/name,dtype='<f4',mode='r') for name in ('precision.f32','precision2.f32')]
        if a.size != b.size or a.size%6:
            raise ValueError('Invalid tensor sizes')
        ((a+b)*.5).tofile(out/'precision.f32')
    for name in names:
        copyfile(src/name,out/name)
    info = dict(config=cfg,source=source.name,control='duplicate' if duplicate else 'collapse')
    (output/'fit.json').write_text(json.dumps(info,indent=2))
    print(source,'->',output)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=BASE/'kernel-pair-196')
    p.add_argument('--reference',type=Path,default=BASE/'normal-limit-196')
    p.add_argument('mode',choices=['equal','average','joint','all'],default='all',nargs='?')
    args = p.parse_args()
    if args.mode in ('all','equal'):
        prepare(args.reference/'wide_joint',args.work/'equal',True)
    if args.mode in ('all','average'):
        prepare(args.work/'pair_cond',args.work/'pair_avg',False)
    if args.mode in ('all','joint'):
        prepare(args.work/'pair_joint',args.work/'joint_avg',False)
