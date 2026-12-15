"""Reproduce the 196^3 GP mixture experiment after the single-kernel and additive fits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'build/isBayCedar'
WORK = BASE/'mixture-196'
RELEASE = ROOT/'build/windows-vs2022/bin/Release'
MODELS = ('shared','means','full')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','prepare','fit','references','render','test','report'],default='all')
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--model',choices=MODELS,help='Limit fit or render to this stage of the experiment')
    args = p.parse_args()
    if args.model and args.stage not in ('fit','render'):
        p.error('Use --model with --stage fit or --stage render')
    work = args.work.resolve()
    models = [args.model] if args.model else MODELS
    data,prior,pairs = [BASE/name for name in ('joint-normal-196','normal-limit-196','kernel-pair-196')]
    release = os.environ.copy()
    release['PYTHONUTF8'] = '1'
    for key,path in [('PATH',RELEASE),('PYTHONPATH',RELEASE/'python')]:
        release[key] = os.pathsep.join([str(path),release.get(key,'')])

    def run(name,*params,falcor=False):
        subprocess.run([sys.executable,'-B',str(HERE/(name+'.py')),*map(str,params)],cwd=ROOT,
                       env=release if falcor else None,check=True)

    def stage(key):
        return args.stage in ('all',key)

    if stage('prepare'):
        run('BakeVisibilityFit','--work',work,'--stage','tools')
        run('CheckMixture')
        run('InitMixture','--out',work/'init')
    if stage('fit'):
        for key in models:
            run('FitJointNormal','--work',work,'--data',data,'--mixture',key,'--max-ell',2,
                '--batch',8192,'--normal-batch',1024,'--accumulate',96,'--name',key)
    if stage('references'):
        controls = BASE/'normal-material'
        for tag,asset,check in (
            ('mesh',None,controls/'196-detail-original.npz'),
            ('original',BASE/'visibility-fit-196/cedar-fit-196.vdb',controls/'196-detail-gpis.npz'),
            ('wide_joint',prior/'wide_joint.vdb',prior/'validation/wide_joint/primary.npz'),
            ('pair_joint',pairs/'pair_joint.vdb',pairs/'validation/pair_joint/primary.npz')):
            params = ['gpis','--model',asset] if asset else ['mesh']
            run('NormalHistogram',*params,'--name',tag,'--out',work/'hist','--check',check,falcor=True)
    if stage('render'):
        def publish(folder,tag,command,*weight):
            vdb = work/(tag+'.vdb')
            subprocess.run([str(work/'CedarField.exe'),command,str(BASE/'cedar-196.vdb'),str(folder),
                            str(vdb),'0.5','2',*map(str,weight)],cwd=ROOT,env=release,check=True)
            run('ValidateJointNormal','--work',work,'--name',tag,'--model',vdb,'--spp',2048,'--histogram',falcor=True)
        for key in models:
            folder = work/key/'fitted'
            meta = json.loads((folder/'mixture.json').read_text())
            publish(folder,key,'apply-mixture',meta['probability_first'])
            run('CheckMixturePaths','--work',work,'--name',key,falcor=True)
            if key=='shared':
                publish(folder,'shared_sum','apply-pair')
    if stage('test'):
        run('TestJointNormal','--work',work,'--data',data,'--reference',prior,'--reference',pairs,
            '--kernel-pair','--sum-of','shared','--max-ell',2,'wide_joint','pair_joint',*MODELS)
    if stage('report'):
        run('ReportMixture','--work',work)


if __name__=='__main__':
    main()
