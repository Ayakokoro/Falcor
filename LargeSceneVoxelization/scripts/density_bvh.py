"""Independent BVH sample sequences per lobe, in payload order."""
import json
import sys
import numpy as np
import mask_bvh as base

work = base.repo / 'build/moana-density-baker'
study = base.repo / 'captures/moana-density'


def verify(src, out):
    control = base.repo/'captures/moana-mask-projection'/out.parent.name/'bake'
    for suffix in ('', '.vmat', '.vbm', '.vpa'):
        assert (out/('cluster.bin'+suffix)).read_bytes()==(control/('cluster.bin'+suffix)).read_bytes(),suffix
    n = int(np.fromfile(out/'cluster.bin.vbm','<u4',count=7)[6])
    ref = base.read_mask(out/'cluster.bin.vbm',n,48)
    surf = np.fromfile(out/'polys.bin','<u4').reshape(n)
    masks = np.fromfile(out/'accepted.bin','<u2').reshape(n,8192)
    normal = np.memmap(out/'normal.bin','<f4',mode='r',shape=(n,8192,3))
    counts = np.fromfile(out/'count.bin','<u4').reshape(n,8)
    assert surf.min()>0 and np.isfinite(normal).all()
    for p in range(n):
        L=int(ref[p,-1]&255).bit_count()
        assert not counts[p,L:].any()
        for k in range(L):
            start=8192*k//L
            cap=8192*(k+1)//L-start
            a,b=32*k//L,32*(k+1)//L
            num=int(counts[p,k])
            assert num<=cap and masks[p,start:start+num].all()
            np.testing.assert_allclose(np.linalg.norm(normal[p,start:start+num],axis=1),1,atol=2e-6)
            if (int(ref[p,-1])>>(k+8))&1:
                assert num>=b-a
                expected=((ref[p,None,:16]>>np.arange(a,b)[:,None])&1)@(1<<np.arange(16))
                np.testing.assert_array_equal(expected,masks[p,start:start+b-a])
    stats=dict(nodes=n,polygons=int(surf.sum()),max_polygons=int(surf.max()),
               active=int(np.count_nonzero(ref[:,16]&255)),total_points=int(counts.sum()),
               incomplete=int(((counts.sum(1)<8192)&((ref[:,16]&255)>0)).sum()),
               verified_area_prefix=True,seconds=float((out/'elapsed.txt').read_text()))
    (out/'verified.json').write_text(json.dumps(stats,indent=2))
    print(out.parent.name,stats,flush=True)


if __name__=='__main__':
    for task in sys.argv[1:]:
        if task=='build':
            base.build(work,'LSV_MASK_BVH','MaskBake.exe',
                       extra_defines=('LSV_MASK_PROJECTION=1','LSV_MASK_DENSITY=1'))
        elif task in ('original','moana'):
            base.run(task,root=study,work=work,verify=verify)
        else:
            raise ValueError(task)
