"""Run the forced GP separation experiment after RunMixture.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from RunMixture import BASE, HERE, RELEASE, ROOT, WORK as MIXTURE


def verify(work):
    """Check the controls on all voxels, including the frozen tree and background."""
    src = BASE/'visibility-fit-196/base'
    info = json.loads((src/'field.json').read_text())
    active = np.fromfile(src/'sigma.f32',dtype='<f4')>.1*info['voxel_size']
    with np.load(work/'targets.npz') as data:
        use = (data['weight']>1.e-6).all(1)
    chosen = np.flatnonzero(active)[use]
    fixed = np.ones(len(active),dtype=bool)
    fixed[chosen] = False
    def grid(name,key):
        root = MIXTURE if name=='shared' else work
        path = root/name/'fitted'/(key+'.f32')
        channels = 6 if key.startswith('precision') else 1
        return np.memmap(path,mode='r',dtype='<f4').reshape(len(active),channels)

    def identical(a,b,mask=None):
        for i in range(0,len(a),131072):
            j = slice(i,i+131072)
            if mask is None:
                ok = np.array_equal(a[j],b[j])
            else:
                ok = np.array_equal(a[j][mask[j]],b[j][mask[j]])
            if not ok:
                raise AssertionError(f'Unexpected change to {a.filename} or {b.filename}')

    for name in ('moment','axes','split','calibrated','refit'):
        path = work/name/'fitted/mixture.json'
        if json.loads(path.read_text())['probability_first']!=.5:
            raise ValueError('Only equal-weight models belong to this comparison')
        identical(grid('shared','sigma'),grid(name,'sigma'))
        identical(grid('shared','mean'),grid(name,'mean'),None if name in ('moment','axes') else ~active)
        if name in ('split','calibrated'):
            identical(grid('shared','mean'),grid(name,'mean2'),~active)
    axes = []
    for k in ('precision','precision2'):
        for name in ('moment','axes'):
            identical(grid('shared',k),grid(name,k),fixed)
        for name in ('split','calibrated'):
            identical(grid('axes',k),grid(name,k))
        identical(grid('shared',k),grid('refit',k))
        q = grid('axes',k)[chosen].astype(float)
        eig, vec = np.linalg.eigh(q[:,[[0,3,4],[3,1,5],[4,5,2]]])
        np.testing.assert_allclose(eig,np.broadcast_to([.25,.25,.32**-2],eig.shape),atol=2.e-6,rtol=1.e-6)
        axes.append(vec[:,:,2])
    angles = np.degrees(np.arccos(np.abs((axes[0]*axes[1]).sum(1)).clip(max=1.)))
    target = json.loads((work/'axes/fit.json').read_text())['config']['angle_min']
    if angles.min()<target-.001:
        raise AssertionError('Principal axes failed the separation constraint')
    def means(name):
        a,b = (grid(name,k)[active].astype(float) for k in ('mean','mean2'))
        return .5*(a+b),a-b
    center,delta = means('split')
    _,new = means('calibrated')
    np.testing.assert_allclose(center,grid('shared','mean')[active],atol=1.e-7)
    np.testing.assert_allclose(delta,new,rtol=0.,atol=2.e-7)
    if np.max(np.abs(delta)-2*grid('shared','sigma')[active])>2.e-7:
        raise ValueError('Mean contrast exceeded the cap')
    stats = dict(nodes=len(active),canopy=int(active.sum()),selected=len(chosen),
                 min_angle=float(angles.min()),max_contrast_drift=float(np.max(abs(new-delta))))
    (work/'checks.json').write_text(json.dumps(stats,indent=2))
    print('Verified',stats,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','prepare','calibrate','diagnostics','render','test','report'],default='all')
    p.add_argument('--work',type=Path,default=BASE/'separation-196')
    args = p.parse_args()
    work = args.work.resolve()
    priors = BASE/'normal-limit-196'
    env = os.environ.copy()
    env.update(PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1')
    release = env.copy()
    for key,path in [('PATH',RELEASE),('PYTHONPATH',RELEASE/'python')]:
        release[key] = os.pathsep.join([str(path),release.get(key,'')])
    def run(name,*params,falcor=False):
        subprocess.run([sys.executable,'-B',str(HERE/(name+'.py')),*map(str,params)],
                       cwd=ROOT,env=release if falcor else env,check=True)
    def stage(name):
        return args.stage in ('all',name)

    names = ('moment','axes','split','calibrated','refit')
    if stage('prepare'):
        run('SeparationTargets','--out',work/'targets.npz')
        run('ForceSeparation','--work',work)
    if stage('calibrate'):
        run('CalibrateSeparation','--work',work)
        run('CalibrateSeparation','--work',work,'--control')
    if stage('diagnostics'):
        verify(work)
        run('MeasureSeparation','--work',work,MIXTURE/'shared',MIXTURE/'full',*(work/k for k in names))
    if stage('render'):
        for name in (*names,'axes_sum'):
            additive = name=='axes_sum'
            folder = work/('axes' if additive else name)/'fitted'
            vdb = work/(name+'.vdb')
            cmd = 'apply-pair' if additive else 'apply-mixture'
            weight = [] if additive else ['0.5']
            subprocess.run([str(MIXTURE/'CedarField.exe'),cmd,str(BASE/'cedar-196.vdb'),str(folder),
                            str(vdb),'0.5','2',*weight],cwd=ROOT,env=release,check=True)
            run('ValidateJointNormal','--work',work,'--name',name,'--model',vdb,
                '--spp',2048,'--histogram',falcor=True)
    if stage('test'):
        run('TestJointNormal','--work',work,'--data',BASE/'joint-normal-196',
            '--reference',priors,'--reference',MIXTURE,'--kernel-pair','--sum-of','axes',
            '--max-ell',2,'wide_joint','shared','full',*names)
    if stage('report'):
        run('ReportSeparation','--work',work)


if __name__=='__main__':
    main()
