"""Render nested 32,128,512-point 16-direction masks, isolated from production.

python -B scripts/moana_comparison/joint_visibility/density_render.py --deploy --calibrate original
python -B scripts/moana_comparison/joint_visibility/density_render.py original moana
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WORK = REPO/'build/moana-density'
RUNTIME = WORK/'runtime'
STUDY = REPO/'captures/moana-density'
OLD = REPO/'captures/moana-mask-projection'
BUDGETS = (32,128,512)


def deploy():
    src = REPO/'build/moana-transfer/runtime'
    if not (RUNTIME/'Mogwai.exe').is_file():
        shutil.copytree(src, RUNTIME, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('*.pdb','__pycache__','*.log','*.pyc'))
    shader = Path('shaders/RenderPasses/Voxelization')
    ray = shader/'RayMarching.ps.slang'
    contents = (src/ray).read_text(encoding='utf8')
    # Restore the four lighting settings used in the 32-point experiment.
    trigger = 'if (jointLight <= 3) valid = sampleSceneLight'
    assert contents.count(trigger) == 1
    (RUNTIME/ray).write_text(contents.replace(trigger,'if (jointLight == 0) valid = sampleSceneLight'),encoding='utf8')
    shutil.copy2(HERE/'Density.slang',RUNTIME/shader/'Joint.slang')


def prefixes(signatures, counts, source, sample_count):
    num = len(source)
    lobes = np.bitwise_count(source).astype(int)
    output = np.zeros((num,sample_count),dtype='<u2')
    flags = source.copy()
    for total in range(1,9):
        for k in range(total):
            lo,hi = sample_count*k//total, sample_count*(k+1)//total
            take = (lobes==total) & (counts[:,k] >= hi-lo)
            begin = signatures.shape[1]*k//total
            output[take,lo:hi] = signatures[take,begin:begin+hi-lo]
            flags[take] |= 256 << k
    # One uint32 per direction for each consecutive word of 32 surface points.
    packed = np.zeros((num, sample_count//32*16 + 1),dtype='<u4')
    for d in range(16):
        mask = np.packbits((output>>d)&1,axis=1,bitorder='little')
        packed[:,d:-1:16] = np.ascontiguousarray(mask).view('<u4')
    packed[:,-1] = flags
    return packed


def mock(words, source):
    # For runtime validation only. Repeat previously accepted samples within
    # each group. 32 must reconstruct the entire archived VBM1 bit for bit.
    lobes = np.bitwise_count(source).astype(int)
    old = np.ascontiguousarray(words[:,:16])
    bits = np.unpackbits(old.view('u1'),axis=1,bitorder='little').reshape(-1,16,32)
    values = np.sum(bits.astype('<u2') << np.arange(16,dtype='<u2')[None,:,None],axis=1,dtype='<u2')
    sig = np.zeros((len(source),8192),'<u2')
    counts = np.zeros((len(source),8),'<u4')
    for total in range(1,9):
        for k in range(total):
            valid = (lobes==total) & ((words[:,16] & (256<<k))!=0)
            a,b = 32*k//total,32*(k+1)//total
            p,q = 8192*k//total,8192*(k+1)//total
            sig[valid,p:q] = values[valid,a:b][:,np.arange(q-p)%(b-a)]
            counts[valid,k] = q-p
    return sig, counts


def pack(case, fit, calibrate, dense_only=False):
    old = OLD/case/'variants/mask'
    header = np.fromfile(old/'cluster.bin.vbm','<u4',count=8)
    assert header[:6].tolist()==[0x314d4256,1,48,68,4,32]
    n = int(header[6])
    words = np.fromfile(old/'cluster.bin.vbm','<u4',offset=48).reshape(n,17)
    source = words[:,16]&255
    lobes = int(np.bitwise_count(source).sum())
    table = np.fromfile(old/'cluster.bin.vmat','<u4',offset=80,count=n*3).reshape(n,3)
    np.testing.assert_array_equal(table[:,1],source)
    if calibrate:
        sig, counts = mock(words,source)
    else:
        src = STUDY/case/'bake'
        sig = np.fromfile(src/'accepted.bin','<u2').reshape(n,8192)
        counts = np.fromfile(src/'count.bin','<u4').reshape(n,8)
        assert np.all(counts.sum(1) <= 8192)
    # The transfer plugin expects L equal-length lobe records. Pack by node
    # instead and pad the tail to the next multiple of L words.
    logical = n*(sum(1+s//2 for s in BUDGETS)+int(dense_only))
    stride = (logical+lobes-1)//lobes
    buf = np.zeros(32+stride*lobes,dtype='<u4')
    prefix = buf.view('<f4')
    prefix[:12]=np.fromfile(REPO/'captures/moana-joint/lights.f32','<f4')
    prefix[12:14]=[lobes,stride-2]
    x,y=(736,352) if case=='original' else (864,224)
    buf[24:28]=[x,y,x+128,y+96]
    fit.mkdir(parents=True,exist_ok=True)
    receipt = dict(scene=case, nodes=n, lobes=lobes, calibration=calibrate, masks={})
    start = 32
    for j, size in enumerate(BUDGETS):
        masks = prefixes(sig,counts,source,size)
        if size==32:
            np.testing.assert_array_equal(masks,words)
        buf[16+j] = start
        buf[start:start+masks.size] = masks.ravel()
        start += masks.size
        receipt['masks'][size] = dict(sha256=hashlib.sha256(masks.tobytes()).hexdigest(),
                stride_bytes=4*masks.shape[1], valid_lobes=int(np.bitwise_count(masks[:,-1]>>8).sum()))
    if dense_only:
        flags=np.fromfile(STUDY/case/'bake/polys.bin','<u4')>=100000
        assert len(flags)==n and 0<flags.sum()<n
        buf[19]=start
        buf[start:start+n]=flags
        start+=n
        receipt.update(dense_count=int(flags.sum()),threshold=100000)
    assert start==32+logical
    buf.tofile(fit/'gpu.bin')
    # Binding is retained for compatibility, but never sampled in modes 0..3.
    (fit/'lut.f16').write_bytes(bytes(32**3*4*2))
    (fit/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(case,receipt,flush=True)


def render(case, ground, job, dense_only=False):
    out = job/'render'
    out.mkdir(exist_ok=True)
    status=out/(ground+'-status.txt')
    status.write_text('running')
    env=dict(os.environ, JOINT_FIT=str(job/'fit'), JOINT_CASE=case, DENSITY_GROUND=ground,
             DENSITY_RENDER=str(out), DENSE_ONLY=str(int(dense_only)), FALCOR_DEVMODE='0')
    args=[str(RUNTIME/'Mogwai.exe'),'--headless','--width','1280','--height','540',
          '--script',str(HERE/'density_capture.py'),'--logfile',str(out/(ground+'-mogwai.log'))]
    with (out/(ground+'-stdout.log')).open('wb') as log:
        p=subprocess.run(args,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    result=status.read_text(encoding='utf8')
    if p.returncode or result!='ok':
        raise RuntimeError(p.returncode,result,out)
    for tag in (['normal','front','side','back'] if case=='original' and not dense_only else [ground]):
        for name in ('off','32','128','512'):
            a=np.load(out/f'{tag}-{name}.npy',allow_pickle=False)
            assert a.shape==(96,128,3) and np.isfinite(a).all() and a.max()>0
            if (name=='32' if dense_only else name in ('off','32')):
                archive='area' if name=='32' else name
                b=np.load(OLD/case/'render'/f'{tag}-{archive}.npy')
                np.testing.assert_allclose(a,b,rtol=0,atol=2.e-6)
                print(case,tag,name,'max abs RGB change',abs(a-b).max(),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scenes',nargs='+',choices=['original','moana'])
    cli.add_argument('--deploy',action='store_true')
    cli.add_argument('--calibrate',action='store_true')
    cli.add_argument('--pack-only',action='store_true')
    cli.add_argument('--dense-only',action='store_true',help='Hold all cells below 100k fragments at 32 points')
    opts=cli.parse_args()
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    if opts.deploy or not (RUNTIME/'Mogwai.exe').exists():
        deploy()
    for case in opts.scenes:
        job=(WORK/'calibration' if opts.calibrate else STUDY)/case
        if opts.dense_only:
            assert not opts.calibrate
            job=job/'dense-only'
        pack(case, job/'fit', opts.calibrate, opts.dense_only)
        if not opts.pack_only:
            for ground in (['normal','black'] if case=='moana' and not opts.dense_only else ['normal']):
                render(case,ground,job,opts.dense_only)
