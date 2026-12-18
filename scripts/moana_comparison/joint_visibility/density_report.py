"""PBRT image checks for 32/128/512 BVH samples on the same 16 directions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

import mask_report as previous
import transfer_report as transfer
import evaluate as joint

root = previous.CAPTURES/'moana-density'
modes = ('off','32','128','512')


def measure(scene, out):
    masks, about = previous.areas(scene,out)
    record = dict(mask=about,lights={})
    preview = dict(subject=np.flatnonzero(masks['subject']).tolist())
    for tag in [*previous.SCENES[scene], 'dense']:
        subset = tag=='dense'
        light = 'normal' if subset else tag
        job = root/scene/'dense-only' if subset else root/scene
        ref, refinfo = previous.reference(scene,light,masks,out)
        f = out/scene/tag
        f.mkdir(exist_ok=True)
        arrays = {'ref':ref}
        data = record['lights'][tag] = {'ref':refinfo}
        gallery = preview[tag] = {}
        for k in modes:
            file = job/'render'/f'{light}-{k}.npy'
            a = np.load(file,allow_pickle=False).astype(float)
            m = joint.read_json(file.with_suffix('.json'))
            assert a.shape==ref.shape and np.isfinite(a).all()
            assert m['light']==light and str(m['mode'])==k and m['scene']==scene
            if subset:
                assert m['dense_threshold']==100000 and m['other_samples']==32
            assert m['samples']==refinfo['samples']==512 and m['seed']==8 and m['directions']==16
            assert m['crop']==refinfo['crop'] and m['lambertDiffuse']
            arrays[k]=a
            entry=data[k]=dict(**transfer.provenance(file,out),**m)
            if k=='32' or (k=='off' and not subset):
                old='off' if k=='off' else 'area'
                other=np.load(previous.CAPTURES/'moana-mask-projection'/scene/'render'/f'{light}-{old}.npy')
                entry['max_replay_diff']=float(abs(a-other).max())
                assert entry['max_replay_diff']<2.e-6
        errors={'ref':np.zeros(ref.shape[:2])}
        for k,a in arrays.items():
            path=f/(k+'.png')
            Image.fromarray(transfer.aces(a)).save(path)
            gallery[k]={'image':joint.export_preview(path)}
        for k,err,mean,path in transfer.flip_maps(f,modes,ref.shape[:2]):
            errors[k]=err
            gallery[k]['flip']=joint.export_preview(path)
        for k,a in arrays.items():
            regions=data[k]['regions']={}
            for name,mask in masks.items():
                row=regions[name]=joint.measure(a,ref,mask,errors[k])
                row['pixels']=int(mask.sum())
                row['rgb_rmse']=float(np.sqrt(np.mean((a[mask]-ref[mask])**2)))
        print(scene,tag,*(f"{k} FLIP {data[k]['regions']['subject']['flip']:.6f}" for k in modes))
    return record,preview


def build(names):
    out=root/'report'
    out.mkdir(parents=True,exist_ok=True)
    data,art={},{}
    for case in names:
        data[case],art[case]=measure(case,out)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['scene','light','region','mode','pixels',*previous.FIELDS,'record_bytes','spp'])
        for scene,d in data.items():
            for tag,items in d['lights'].items():
                for k,row in items.items():
                    for roi,r in row['regions'].items():
                        writer.writerow([scene,tag,roi,k,r['pixels'],*[r[field] for field in previous.FIELDS],
                                         row.get('record_bytes',0),row['samples']])
    (out/'metrics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    page=Path(__file__).with_name('density_view.html').read_text(encoding='utf8')
    stats=joint.read_json(root/'diagnostics/density_stats.json')
    for key,value in [('__METRICS__',data),('__IMAGES__',art),('__STATS__',stats)]:
        page=page.replace(key,json.dumps(value,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    (out/'compare.html').write_text(page,encoding='utf8')


if __name__=='__main__':
    build(sys.argv[1:] or ['original','moana'])
