"""Independent 4096-point, 360-azimuth stress test on three Arcade lobes."""
import csv, os, json, shutil, subprocess, sys
import numpy as np
from arcade_joint import repo, work, study, build


def sweep():
    case=study/'256'
    src=case/'bake'
    out=case/'sweep'
    (out/'nodes').mkdir(parents=True,exist_ok=True)
    with (case/'fit/azimuth.csv').open() as f:
        targets=[row for row in csv.DictReader(f) if float(row['lobe_weight'])>=.25
                 and float(row['min_cos'])>.30 and float(row['mass'])>.2][:3]
    assert len(targets)==3
    (out/'targets.txt').write_text(' '.join(r['payload'] for r in targets))
    shutil.copyfile(src/'lights.f32',out/'lights.f32')
    args=json.loads((src/'command.json').read_text())
    args[0]=str(work/'sweep/ArcadeSweep.exe')
    args[args.index('-o')+1]=str(out/'cluster.bin')
    args[args.index('--tmp-dir')+1]=str(out/'scratch')
    with (out/'sweep.log').open('wb') as log:
        subprocess.run(args,cwd=repo,env=dict(os.environ,LSV_JOINT_DIRECTORY=str(out)),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    for suffix in ('.vmat','.vbm'):
        assert (out/('cluster.bin'+suffix)).read_bytes()==(src/('cluster.bin'+suffix)).read_bytes()
    angles=np.arange(360)*np.pi/180
    view,light=np.fromfile(out/'lights.f32','<f4').reshape(4,3)[:2]
    a=view*(view@light)
    sweep_lights=a+(light-a)*np.cos(angles[:,None])+np.cross(view,light)*np.sin(angles[:,None])
    np.testing.assert_allclose(sweep_lights@view,view@light,atol=1e-6)
    n=json.loads((src/'verified.json').read_text())['nodes']
    directory=np.fromfile(src/'cluster.bin.vmat','<u4',offset=80,count=3*n).reshape(n,3)
    material=np.fromfile(src/'cluster.bin.vmat','<f4',offset=80+12*n).reshape(-1,11)
    result=[]
    for r in targets:
        p,k=int(r['payload']),int(r['source_lobe'])
        raw=out/'nodes'/f'{p}.raw'
        bits=int(np.fromfile(raw,'<u4',count=1)[0])
        assert bits==directory[p,1] and bits&(1<<k)
        group=(bits&((1<<k)-1)).bit_count()
        sums=np.fromfile(raw,'<f8',offset=4).reshape(-1,361)[group]
        assert sums[0]>0
        c=sums[1:]/sums[0]
        cosine=sweep_lights@material[int(directory[p,0])+group,1:4]
        assert np.all((c>=0)&(c<=1))
        pred=float(r['exp'])
        item=dict(payload=p,slot=k,exp=pred,min_cos=float(cosine.min()),values=c.tolist(),
                  smallest=float(c.min()),largest=float(c.max()),mae=float(abs(c-pred).mean()),
                  original128=[float(r[f'v{angle}']) for angle in (0,90,180)])
        result.append(item)
        print(p,k,'min cos',cosine.min(),'range',c.min(),c.max(),'BVH at 0/90/180',c[[0,90,180]],
              'exp',pred,'MAE',item['mae'])
    (out/'results.json').write_text(json.dumps(result,indent=2))
    with (out/'curves.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['payload','lobe','degrees','conditional_visibility','double_exp'])
        for row in result:
            for j,value in enumerate(row['values']):
                w.writerow([row['payload'],row['slot'],j,value,row['exp']])


if __name__=='__main__':
    if 'build' in sys.argv:
        build(work/'sweep','LSV_JOINT_BVH','ArcadeSweep.exe',extra_defines=('LSV_ARCADE_SWEEP=1',))
    sweep()
