"""Measure local stationary survival for one or two SE kernels on the same lattice.

Build Tools/CloudFirstPassage.cpp as a shared library in the output directory if needed.
Each row uses independent short and long Gaussian streams, with h = 0.5 ell_S.
Start positions are knots with positive field value, not starts of positive runs.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import ctypes
import os
import subprocess
import time

import numpy as np
from scipy.fft import rfft, irfft

OUTPUT = Path(__file__).resolve().parents[2] / "build/sunrise/two-scale"
U = np.arange(-60, 161, dtype=float) / 40.
LAGS = 4 * 256
RATIOS = (4, 16, 64, 128)
SHARES = (.01, .025, .0625, .125, .25, .5, .75, .9)


def native(folder):
    folder.mkdir(exist_ok=True, parents=True)
    source = Path(__file__).resolve().parent/"Tools/CloudFirstPassage.cpp"
    binary = (folder/("CloudFirstPassage.dll" if os.name == 'nt' else "CloudFirstPassage.so")).resolve()
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        if os.name == 'nt':
            from PrepareTwoScaleCloud import msvc_environment
            cl, env = msvc_environment()
            subprocess.run([cl,"/nologo","/EHsc","/std:c++17","/O2","/MD","/LD",source,
                            "/link","/out:"+binary.name],cwd=folder,env=env,check=True)
        else:
            subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",source,"-o",binary],check=True)
    lib = ctypes.CDLL(str(binary))
    f = lib.first_passage
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    result = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
    f.argtypes = [vector, vector, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                  ctypes.c_int, ctypes.c_int, result]
    f.restype = None
    return f


def histogram(fn, y, dy, levels=U, lags=LAGS):
    assert 4*len(y)>lags and len(dy)==len(y)
    diff = np.zeros((lags+1, len(levels)+1), np.int32)
    fn(y, dy, len(y), levels[0], levels[1]-levels[0], len(levels), lags, diff)
    return diff


def survival(diff, count):
    failed = diff[:, :-1].cumsum(axis=1).cumsum(axis=0)
    assert (failed[1:]>=failed[:-1]).all() and (failed<=count).all()
    valid = count-failed
    assert np.all(valid[0]>0)
    return (valid / valid[0]).T


def check(fn):
    # Brute force all derivative roots on a small periodic test, including
    # double crossings in one segment and cuts across the periodic seam.
    rng = np.random.default_rng(152)
    levels = np.arange(-16, 17)/8.
    for y, dy in [(rng.normal(size=96),rng.normal(size=96)*4),
                  (np.ones(96)*.2, np.tile([-4.,4.],48)),
                  (np.full(96,.333),np.zeros(96))]:
        a = np.asarray(y)
        b = np.asarray(dy)
        diff = np.roll(a,-1)-a
        c = 3*diff-2*b-np.roll(b,-1)
        d = b+np.roll(b,-1)-2*diff
        mins = []
        for jet in zip(d,c,b,a):
            poly = np.poly1d(jet)
            roots = [r.real for r in poly.deriv().r if np.isreal(r)]
            for x in np.arange(4)/4.:
                pts = [x, x+.25]+[r for r in roots if x<=r<=x+.25]
                mins.append(min(poly(pts)))
        out = histogram(fn,a,b,levels,31)[:, :-1].cumsum(axis=1).cumsum(axis=0)
        for k in range(32):
            lowest = a if not k else np.array([min((mins+mins)[4*i:4*i+k]) for i in range(len(a))])
            expected = (lowest[:,None]+levels[None,:]<=0).sum(0)
            np.testing.assert_array_equal(out[k],expected)


def stencil(n, ratio):
    # LatticeNoise.slang varyingWeight(), without spatial parameter gradients.
    # FFT only accelerates the finite periodic convolution at the knots.
    dx = .5/ratio
    x = np.arange(-6*ratio, 6*ratio+1)*dx
    q = np.clip((3.-np.abs(x))*2., 0., 1.)
    w = .893243842*np.sqrt(dx)*np.exp(-x*x)
    smooth = q*q*(3.-2*q)
    value = w*smooth
    slope = dx*w*(-12.*np.sign(x)*q*(1-q)-2*x*smooth)
    return rfft(np.stack((value,slope)), n=n, axis=-1)


def estimate(fn, batches, seed, jobs):
    n = 1 << 17
    filters = {ratio:stencil(n,ratio) for ratio in (1,)+RATIOS}
    specs = [(1,0.)]+[(r,s) for r in RATIOS for s in SHARES]
    def one(batch):
        rng = np.random.default_rng([seed,batch])
        z = rfft(rng.standard_normal((2,n)),axis=-1)
        short = irfft(filters[1]*z[0],axis=-1)
        result = np.empty((len(specs), LAGS+1, len(U)+1),dtype=np.int32)
        result[0] = histogram(fn,*short)
        for i,ratio in enumerate(RATIOS):
            long = irfft(filters[ratio]*z[1],axis=-1)
            for j,w in enumerate(SHARES):
                both = np.sqrt(1-w)*short+np.sqrt(w)*long
                result[1+i*len(SHARES)+j] = histogram(fn,*both)
        return result
    total = np.zeros((len(specs),LAGS+1,len(U)+1),np.int64)
    start = time.time()
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        for offset in range(0,batches,jobs):
            size = min(jobs,batches-offset)
            for hist in executor.map(one,range(offset,offset+size)):
                total += hist
            print(f"seed {seed}, {offset+size}/{batches} chunks, {time.time()-start:.1f}s",flush=True)
    curves = np.array([survival(r,n*batches) for r in total],dtype=np.float32)
    return dict(survival=curves, specs=specs, u=U, knots=n*batches, seed=seed,
                lags_in_ell=np.arange(LAGS+1)/8.)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=OUTPUT)
    p.add_argument('--batches', type=int, help='Override default 128 train, 256 test or 96 repeat batches')
    p.add_argument('--jobs', type=int, default=5)
    p.add_argument('--split', choices=('train','test','repeat'), default='train')
    args = p.parse_args()
    if args.batches is None:
        args.batches = dict(train=128,test=256,repeat=96)[args.split]
    if min(args.batches,args.jobs)<1:
        p.error("jobs and batches must be positive")
    fn = native(args.folder)
    check(fn)
    print('Cubic minimum and first-passage checks passed.', flush=True)
    data = estimate(fn,args.batches,dict(train=205377,test=97452,repeat=427610)[args.split],args.jobs)
    np.savez(args.folder/('lut_'+args.split+'.npz'), **data)
