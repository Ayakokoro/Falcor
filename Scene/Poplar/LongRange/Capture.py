"""Run the actual Falcor cubic and fixed-majorant Delta comparisons.

Use the Falcor Python environment described in ../README.md. The reference
and old local fits in build/Poplar are produced by the parent experiment.
"""
import argparse
import subprocess
import sys

import numpy as np

from Rays import HERE, OUT

SINGLE=('macro','single','dual','fixed','signed','free')
MOMENT=('macro','dual','free')
MIX=('mix','mixdual')
SEEDS=(37183,104729)


def capture(run,output,methods,seed,primary_only,spp,levels,skip):
    todo=[]
    for method in methods:
        def exists(n,view):
            name=f'{method}-{n}'
            asset=OUT/run/(name+'.gpis')
            p=OUT/output/(name+'-'+view+'.npz')
            if not p.exists() or p.stat().st_mtime<asset.stat().st_mtime: return False
            with np.load(p) as f:
                return (int(f['seed'])==seed and int(f['width'])==160 and int(f['spp'])==spp and
                        ('radiance' in f or primary_only) and f['hit'].shape==(160,160))
        if not skip or not all(exists(n,v) for n in levels for v in ('front','oblique')):
            todo.append(method)
    if not todo: return
    print(run,output,todo,seed,spp,flush=True)
    cmd=[sys.executable,'-B','-u',str(HERE.parent/'RenderGPIS.py'),'--folder',str(OUT/run),
         '--output',str(OUT/output),'--width','160','--spp',str(spp),'--seed',str(seed),
         '--methods',*todo,'--levels',*map(str,levels)]
    if primary_only: cmd.append('--primary-only')
    subprocess.run(cmd,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--levels',nargs='+',type=int,default=[16,32,8])
    p.add_argument('--batch',nargs='+',choices=['main','moment','refined','mixture','repeat'],
                   default=['main','moment','refined','mixture','repeat'])
    p.add_argument('--skip-existing',action='store_true')
    args=p.parse_args()
    for rep,seed in enumerate(SEEDS):
        def render(run,output,methods,delta=0,mixture=False):
            if rep and 'repeat' not in args.batch: return
            name='repeat/'+output if rep else output
            capture(run,name,methods,seed+delta,rep or mixture,128 if mixture else 256,
                    args.levels,args.skip_existing)
        if 'main' in args.batch:
            render('full','render',SINGLE)
        if 'moment' in args.batch:
            render('moment','calibrated',MOMENT)
        if 'refined' in args.batch:
            render('calibrated4800','refined',MOMENT)
        if 'mixture' in args.batch:
            # Stratified 50/50 first-flight estimator. Combining secondary
            # lighting images would reuse a class along an entire light path.
            for i in (0,1):
                render('full','render',[m+str(i) for m in MIX],i*400003,True)


if __name__=='__main__':
    main()
