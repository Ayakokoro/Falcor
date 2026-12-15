"""Reproduce the transverse-completion ablations on the frozen shared Cedar field."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from BakeTransverse import DEFAULT
from CaptureTransverse import MODES
from RunMixture import BASE, HERE, RELEASE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','prepare','test','render','report'),default='all')
    parser.add_argument('--work',type=Path,default=DEFAULT)
    parser.add_argument('--model',choices=MODES,help='Render just one of the comparisons')
    args = parser.parse_args()
    if args.model and args.stage!='render':
        parser.error('Use --model only with --stage render')
    work = args.work.resolve()
    env = os.environ.copy()
    env.update(PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1')
    release = env.copy()
    for key,path in [('PATH',RELEASE),('PYTHONPATH',RELEASE/'python')]:
        release[key] = os.pathsep.join([str(path),release.get(key,'')])

    def run(name,*params,falcor=False):
        subprocess.run([sys.executable,'-B',str(HERE/(name+'.py')),*map(str,params)],
                       cwd=ROOT,env=release if falcor else env,check=True)

    if args.stage in ('all','prepare'):
        targets = BASE/'separation-196/targets.npz'
        if not targets.exists():
            targets = work/'targets.npz'
            run('SeparationTargets','--out',targets)
        run('BakeTransverse','--work',work,'--targets',targets)
    if args.stage in ('all','test'):
        run('TestTransverse','--work',work)
    if args.stage in ('all','render'):
        names = [args.model] if args.model else list(MODES)
        run('CaptureTransverse','--work',work,*names,falcor=True)
    if args.stage in ('all','report'):
        run('ReportTransverse','--work',work)


if __name__=='__main__':
    main()
