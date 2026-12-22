"""Assemble a self-contained offline comparison from measured linear data."""
import csv
import json

import numpy as np

from Cases import observed
from Summarize import base, read_native, native, scores, LEVELS, OUT, HERE
from Rays import SCAN

CARDS={'local':['dual'],'full':['macro','single','dual','free','signed','mixdual'],
       'moment':['macro','dual','free'],'calibrated4800':['macro','dual','free']}


def csv_data(name):
    def value(s):
        if not s: return None
        try: return float(s)
        except ValueError: return s
    with (OUT/name).open(newline='') as f:
        return [{k:value(x) for k,x in line.items()} for line in csv.DictReader(f)]


def picture(p,ref,roi):
    full='radiance' in p
    t=1.-p['hit']
    display=base.display(p) if full else dict(T=base.png(np.repeat(t[:,:,None],3,axis=2)))
    display.pop('depth',None)
    display['diff']=base.png(base.palette(abs(p['hit']-ref['hit'])/.5)*roi[:,:,None])
    return display


def cameras():
    result={}
    for view,angle in base.VIEWS.items():
        ref=base.read(OUT.parent/f'ref-{view}.npz')
        roi=base.silhouette(160,angle)
        result[view]={'ref':picture(ref,ref,roi)}
        for run,methods in CARDS.items():
            folder={'local':OUT.parent,'full':OUT/'render','moment':OUT/'calibrated',
                    'calibrated4800':OUT/'refined'}[run]
            for n in LEVELS:
                for m in methods:
                    p=read_native(folder,m,n,view,0)
                    result[view][f'{run}-{m}-{n}']=picture(p,ref,roi)
    return result


def maps():
    with np.load(OUT/'test.npz') as f:
        keys=f['keys']
        ids=[i for i,k in enumerate(keys) if k.endswith('_LR') and not k.startswith(('slant','across'))]
        y=f['rays'][ids,:,7]>f['rays'][ids,:,6]
    def tile(y):
        g=y.reshape(-1,16,6,16,6).mean((2,4))
        return [base.png(np.repeat(a[:,:,None],3,axis=2)) for a in g]
    data={'ref':tile(y),'keys':keys[ids].tolist(),'ct':(y.mean(1)*100.).tolist()}
    for n in LEVELS:
        for run,methods in {'full':['macro','single','dual','signed','free','four','mix','mixdual','absfree'],
                            'local':['dual'],'moment':['free','dual','macro'],
                            'calibrated4800':['free']}.items():
            for method in methods:
                tag=f'{run}_{method}-{n}'
                with np.load(OUT/'test'/f'{tag}.npz') as f:
                    data[tag]=tile(f['prob'][:,ids].mean(0))
                records=json.loads((OUT/'test'/f'{tag}.json').read_text())['windows']
                data[tag+'_scores']=[[records[k]['T_model'],records[k]['mae'],records[k]['joint_tv']] for k in keys[ids]]
    return data


def evidence():
    take=lambda file:json.loads((OUT/file).read_text())
    pos=take('bounds.json')['positive']
    neg=take('intervals.json')['scan']['128']
    void=~np.load(SCAN)['solid']
    show=[]
    for w in [pos,neg]:
        rect=w.get('footprint',w)
        obs=observed(void,w)
        shape=tuple(np.diff(rect[k])[0] for k in ('y','x'))
        status=obs[3].astype(int)+2*obs[4].astype(int)
        show.append(dict(prob=obs.mean(1).tolist(),status=status.reshape(shape).tolist()))
    return show


def main():
    scores()
    measurements=native()
    def grouped(name):
        return {str(n):[r for r in csv_data(name) if r['level']==n] for n in LEVELS}
    data=dict(images=cameras(),maps=maps(),native=measurements,
              trials=grouped('replication.csv'),cases=evidence(),
              curves=csv_data('test/curves.csv')+csv_data('test/curves-axis.csv')+csv_data('test/curves-4800.csv'),
              calibrated=csv_data('calibration/results.csv'),scores=csv_data('scores.csv'),
              memory=csv_data('test/memory.csv'),inside=csv_data('interior/scores.csv'),
              restart=csv_data('test/restart-fine.csv'),
              corr=csv_data('test/correlations.csv'),quadrature=csv_data('render/quadrature.csv'))
    template=(HERE/'Template.html').read_text(encoding='utf8')
    page=template.replace('/*DATA*/null',json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False))
    (OUT/'report.html').write_text(page,encoding='utf8')
    print(OUT/'report.html',len(page),'characters',len(measurements),'native renders')


if __name__=='__main__':
    main()
