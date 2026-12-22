"""Check packaged assets, links, embedded PNGs and reported numerical relationships."""
import argparse
import base64
import csv
import hashlib
import json
import re
import struct
import zlib

import numpy as np

from Rays import HERE, OUT


def check_png(blob):
    data=base64.b64decode(blob,validate=True)
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    k=8
    compressed=bytearray()
    while k<len(data):
        n,=struct.unpack_from('>I',data,k)
        kind,payload=data[k+4:k+8],data[k+8:k+8+n]
        crc,=struct.unpack_from('>I',data,k+8+n)
        assert crc==zlib.crc32(kind+payload)&0xffffffff
        k+=12+n
        if kind==b'IHDR':
            w,h,bits,fmt=struct.unpack_from('>IIBB',payload)
            assert w==h and w in (16,160) and bits==8 and fmt==2
        if kind==b'IDAT': compressed.extend(payload)
    assert kind==b'IEND' and k==len(data)
    assert len(zlib.decompress(compressed))==h*(1+w*3)


def records(name):
    with (OUT/name).open(newline='') as f: return list(csv.DictReader(f))


def verify(skip_previews=False,original_pack=False):
    manifest=json.loads((HERE/'Models/manifest.json').read_text())
    assert len(manifest['models'])==9
    for tag,meta in manifest['models'].items():
        path=HERE/'Models'/(tag+'.gpis')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
        if not original_pack:
            assert path.read_bytes()==(OUT/manifest['fit']/path.name).read_bytes()
        assert meta['iterations']==4800 and meta['bytes']==path.stat().st_size
        if tag.startswith('free'): assert meta['min_angle']<0.<meta['max_angle']
    assert (OUT/'viewer.txt').read_text().startswith('PASS')
    for path in (HERE/'README.md',HERE/'Experiments.md',HERE.parent/'README.md'):
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf8')):
            if not link.startswith(('http','#')):
                target=(path.parent/link).resolve()
                if skip_previews and target.parent==OUT and target.suffix=='.png':
                    continue
                assert target.exists(),(path,link)
    native=records('native.csv')
    assert len(native)==204
    assert len({tuple(r[k] for k in ('source','method','level','view','seed')) for r in native})==len(native)
    assert all(0<=float(r['T_mae_pp'])<=100 and int(r['spp'])==256 for r in native)
    for r in native:
        if r['source']=='calibrated4800' and int(r['replicate'])==0:
            assert r['rgb_mae'] and r['normal_l2'] and r['depth_mae']
    for row in records('replication.csv'):
        m,n=row['method'],row['level']
        values=[]
        for group in ('full','rep2','rep3'):
            p=json.loads((OUT/'test'/f'{group}_{m}-{n}.json').read_text())
            x=[v['mae'] for k,v in p['windows'].items() if k.endswith('_LR')
               and k.split('_')[0] in ('axial','near','tilt')]
            assert len(x)==6
            values.append(np.mean(x))
        np.testing.assert_allclose([float(row['mae']),float(row['mae_std'])],[np.mean(values),np.std(values,ddof=1)])
    for label in ('test','interior'):
        t=np.load(OUT/f'{label}.npz')
        r=t['rays']
        y=r[:,:,7]>r[:,:,6]
        for i,k in enumerate(t['keys']):
            if k.endswith('_LR'):
                np.testing.assert_array_equal(y[i-2]&y[i-1],y[i])
    for folder in ('render','calibrated','refined'):
        r=records(folder+'/quadrature.csv')
        assert max(abs(float(v['bias_pp'])) for v in r)<.12
    for file in ('test/restart.csv','test/restart-fine.csv'):
        r=records(file)
        assert len(r)==3*3*6*7
        for n in ('8','16','32'):
            for m in ('macro','single','dual','four','free','absfree'):
                rows=[v for v in r if v['n']==n and v['method']==m]
                means=[]
                for k in ('4','2','1'):
                    matches=[row for row in rows if row['stride']==k]
                    assert len(matches)==7 and matches[-1]['window']=='mean'
                    means.append(matches[-1])
                    for score in ('pieces','continuous_mae','reset_mae','change_abs','brier'):
                        np.testing.assert_allclose(float(means[-1][score]),np.mean([float(v[score]) for v in matches[:-1]]))
                assert np.all(np.diff([float(a['pieces']) for a in means])>0.)
                if m=='macro': assert max(float(a['change_abs']) for a in means)<.1
    r=records('test/correlations.csv')
    assert len(r)==3*7
    for v in r:
        assert 0<=float(v['below_minus_01_pct'])<=float(v['negative_pct'])<=100
        assert -1<=float(v['rho_min'])<=float(v['rho_q05'])<=float(v['rho_median'])<=1
        a=float(v['ray_negative_pct'])/100
        for k in ('delta_T_pp','delta_Brier'):
            np.testing.assert_allclose(float(v[k]),a*float(v['neg_'+k])+(1.-a)*float(v['rest_'+k]))
    html=(OUT/'report.html').read_text(encoding='utf8')
    assert '/*DATA*/null' not in html
    for link in re.findall(r'href="([^"]+)"',html):
        if not link.startswith(('http','#')): assert (OUT/link).exists(),link
    images=re.findall(r'data:image/png;base64,([0-9A-Za-z/+=]+)',html)
    assert len(images)>450
    for img in images: check_png(img)
    print('PASS',len(images),'embedded PNGs, 9 JGP1s,',len(native),'measurements, links, masks and trial summaries')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-previews',action='store_true',help='Do not require optional browser screenshots.')
    p.add_argument('--original-pack',action='store_true',help='Keep the original release pack when checking reruns.')
    verify(**vars(p.parse_args()))
