"""D3D12 path-level check for a two-component Cedar mixture.

Render identical random streams forced to each component, then at the fitted
weight. Every sample's direct and indirect color plus primary normal and depth
must jointly match one and the same forced component.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def verify(work,label,frames):
    import falcor as f
    from RenderGPIS import CAMERA, HERE, OUTPUT, cedar_graph
    from RenderNormalMaterial import read
    from RenderVisibilityLOD import SEED, configure

    src = OUTPUT/'cedar-196.vdb'
    field = work/label/'fitted'
    weight = json.loads((field/'mixture.json').read_text())['probability_first']
    app = f.Testbed(width=640,height=400,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(CAMERA)
    info = configure(app,json.loads((HERE/'geometry/model.json').read_text(encoding='utf-8')),196,'detail',0)

    def samples(asset,name):
        graph = cedar_graph(app.create_render_graph(name),asset)
        outputs = ['GPIS.color','GPIS.normalDepth']
        for key in outputs:
            graph.mark_output(key)
        app.render_graph = graph
        graph.get_pass('GPIS').set_properties(dict(seed=SEED+98765))
        rows = []
        for _ in range(frames):
            app.frame()
            rows.append(np.concatenate([read(graph,k,info['height'],info['width']) for k in outputs],axis=-1))
        result = np.stack(rows)
        if not np.isfinite(result).all():
            raise AssertionError('Non-finite samples')
        return result

    with tempfile.TemporaryDirectory(dir=work) as temp:
        def forced(p,name):
            dest = Path(temp)/(name+'.vdb')
            subprocess.run([str(work/'CedarField.exe'),'apply-mixture',str(src),str(field),
                            str(dest),'0.5','2',str(p)],check=True)
            return samples(dest,name)
        a = forced(1,'First')
        b = forced(0,'Second')
        m = samples(work/(label+'.vdb'),'Mixture')
    ma = np.all(m==a,axis=-1)
    mb = np.all(m==b,axis=-1)
    different = np.any(a!=b,axis=-1)
    n = int(different.sum())
    exact = int((ma | mb).sum())
    result = dict(samples=ma.size,exact=exact,distinct=n,probability_first=weight,
                  first_fraction=float((ma&different).sum()/max(1,n)),
                  unmatched=ma.size-exact)
    print(result,flush=True)
    if n<1000 or result['unmatched'] or abs(result['first_fraction']-weight) > 6*(.25/n)**.5:
        raise AssertionError('Inconsistent per-path component')
    (work/label/'paths.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path(__file__).resolve().parents[2]/'build/isBayCedar/mixture-196')
    p.add_argument('--name',default='full')
    p.add_argument('--frames',type=int,default=128)
    args = p.parse_args()
    verify(args.work,args.name,args.frames)
