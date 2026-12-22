"""Collect the same metrics across independent training sets and native render seeds."""
import csv
import json
import sys
import numpy as np
from Capture import SINGLE, MOMENT, MIX, SEEDS
from Rays import HERE, OUT

sys.path.insert(0,str(HERE.parent))
import Report as base
sys.path.pop(0)

LEVELS=(8,16,32)
REPLICATED=('macro','single','dual','positive','signed','free','absfree','absfit','four','mix','mixdual')
RUNS=('full','rep2','rep3')
FAMILIES={'local':('macro','single','dual'),
          'full':(*REPLICATED,'folded','rectify','fixed'),
          'cell':('macro','single','dual','signed','mixdual'),
          'hold':('macro','single','dual','signed'),
          'augmented':MOMENT,'moment':MOMENT,'calibrated4800':MOMENT,
          'rep2':REPLICATED,'rep3':REPLICATED}


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def scores():
    combined={}
    groups=[]
    detail=[]
    for run,methods in FAMILIES.items():
        for m in methods:
            for n in LEVELS:
                tag=f'{run}_{m}-{n}'
                p=OUT/'test'/(tag+'.json')
                data=json.loads(p.read_text())
                combined[run,m,n]=data
                info=dict(source=run,method=m,n=n,tiles=data['tiles'])
                for k,v in data['groups'].items(): groups.append(dict(**info,group=k,**v))
                for k,v in data['windows'].items(): detail.append(dict(**info,window=k,**v))
    write('scores.csv',groups)
    write('windows.csv',detail)
    table=[]
    for n in LEVELS:
        for m in REPLICATED:
            row=dict(level=n,method=m)
            for k in ('mae','joint_tv','brier','cov_mae','bias','T_model'):
                a=np.array([combined[r,m,n]['groups']['long'][k] for r in RUNS])
                row[k]=a.mean()
                row[k+'_std']=a.std(ddof=1)
                row[k+'_min']=a.min()
                row[k+'_max']=a.max()
            for length in (256,448):
                row[f'T{length}']=np.mean([combined[r,m,n]['windows'][f'{d}_{length}_LR']['mae']
                                           for r in RUNS for d in ('axial','near','tilt')])
            print(n,m,*(round(row[k],4) for k in ('mae','mae_std','brier','joint_tv')))
            table.append(row)
    write('replication.csv',table)
    extra=[]
    for name in ('base','augmented','moment','calibrated4800'):
        with (OUT/'interior'/(name+'.csv')).open(newline='') as f:
            extra.extend(csv.DictReader(f))
    write('interior/scores.csv',extra)
    return combined


def read_native(folder,method,n,view,rep):
    suffix=f'-{n}-{view}.npz'
    if method not in MIX:
        f=folder/(method+suffix)
        with np.load(f) as data:
            full='radiance' in data
            if not full:
                return dict(hit=data['hit'].astype(float),spp=int(data['spp']),seed=int(data['seed']))
        p=base.read(f)
        p['seed']=int(np.load(f)['seed'])
        return p
    a,b=[np.load(folder/(method+str(j)+suffix)) for j in (0,1)]
    assert int(a['seed'])==SEEDS[rep] and int(b['seed'])==SEEDS[rep]+400003
    assert int(a['spp'])==int(b['spp'])==128
    return dict(hit=.5*(a['hit']+b['hit']).astype(float),spp=256,seed=SEEDS[rep])


def native(coverage=True):
    rows=[]
    for view,degree in base.VIEWS.items():
        ref=base.read(OUT.parent/f'ref-{view}.npz')
        roi=base.silhouette(ref['width'],degree)
        for rep,seed in enumerate(SEEDS):
            for run,methods,root in [('local',FAMILIES['local'],OUT.parent),('full',(*SINGLE,*MIX),OUT),
                                     ('moment',MOMENT,OUT),('calibrated4800',MOMENT,OUT)]:
                folder=root/'repeat' if rep else root
                if run!='local':
                    folder/={'moment':'calibrated','calibrated4800':'refined','full':'render'}[run]
                for n in LEVELS:
                    for m in methods:
                        a=read_native(folder,m,n,view,rep)
                        assert a['seed']==seed and a['spp']==256
                        if not np.isfinite(a['hit']).all() or a['hit'].min()<0 or a['hit'].max()>1:
                            raise ValueError('Invalid first-hit probabilities')
                        t=1.-a['hit'][roi]
                        ref_t=1.-ref['hit'][roi]
                        info=dict(source=run,view=view,level=n,method=m,seed=seed,replicate=rep,
                                  ct_T=ref_t.mean()*100.,mean_T_pct=t.mean()*100.,
                                  T_mae_pp=100.*np.abs(t-ref_t).mean(),spp=a['spp'])
                        if 'radiance' in a:
                            stats,_=base.measure(a,ref,roi)
                            info.update(stats)
                        rows.append(info)
    if coverage: write('native.csv',rows)
    return rows


if __name__=='__main__':
    scores()
    if '--scores-only' not in sys.argv: native()
