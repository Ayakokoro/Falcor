"""Package the two training-only unoriented leaf axes as a sparse transverse prior."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


ROOT = Path(__file__).resolve().parents[2]/'build/isBayCedar'
DEFAULT = ROOT/'transverse-196'
HEADER = struct.Struct('<8s4I')
RECORD = np.dtype([('node','<u4'),('axes','<f4',(2,4))])


def read_axes(path, shape):
    with path.open('rb') as f:
        tag,x,y,z,n = HEADER.unpack(f.read(HEADER.size))
        if tag!=b'CEDARTR1' or (z,y,x)!=tuple(shape) or path.stat().st_size!=HEADER.size+n*RECORD.itemsize:
            raise ValueError('Wrong sidecar format or grid')
        records = np.fromfile(f,dtype=RECORD,count=n)
    a,u = records['axes'],records['node']
    if (not n or u[-1]>=x*y*z or (u[1:]<=u[:-1]).any() or not np.isfinite(a).all()
            or np.min(a[:,:,3])<0. or not np.allclose(a[:,:,3].sum(1),1.,atol=1.e-6)
            or not np.allclose((a[:,:,:3]**2).sum(2),1.,atol=1.e-6)):
        raise ValueError('Invalid axis samples')
    return records


def bake(work, targets):
    base = ROOT/'visibility-fit-196/base'
    field = json.loads((base/'field.json').read_text())
    nodes = np.flatnonzero(np.fromfile(base/'sigma.f32',dtype='<f4')>.1*field['voxel_size'])
    with np.load(targets) as f:
        a,w,count = f['axes'],f['weight'],len(f['xyz'])
    if (a.shape!=(len(nodes),2,3) or w.shape!=a.shape[:2] or
            not np.isfinite(w).all() or (w<0).any()):
        raise ValueError('Training target and active grid disagree')
    # Conditional on choosing a node, sample a cluster in proportion to
    # its accumulated trilinear mass. No target direction or image at inference.
    valid = w.sum(1)>1.e-6
    records = np.empty(valid.sum(),dtype=RECORD)
    records['node'] = nodes[valid]
    records['axes'][:,:,:3] = a[valid]
    records['axes'][:,:,3] = w[valid]/w[valid].sum(1,keepdims=True)
    work.mkdir(parents=True,exist_ok=True)
    path = work/'axes.bin'
    with path.open('wb') as f:
        f.write(HEADER.pack(b'CEDARTR1',*field['shape'][::-1],len(records)))
        records.tofile(f)
    np.testing.assert_array_equal(read_axes(path,field['shape']),records)
    meta = dict(nodes=len(nodes),observed=len(records),both=int((w>1.e-6).all(1).sum()),
                train_hits=count,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (work/'axes.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=DEFAULT)
    p.add_argument('--targets',type=Path,default=ROOT/'separation-196/targets.npz')
    args = p.parse_args()
    bake(args.work,args.targets)
