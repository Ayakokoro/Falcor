"""Check every mask prefix and count front-facing, unsupported center directions."""
from pathlib import Path
import numpy as np
from experiment import jobs, grid, read, write, masks, out

sizes=(32,128,512)
def centers():
    p=np.mgrid[0:4,0:4][::-1].reshape(2,16).T*.5-.75
    z=1-np.abs(p).sum(1)
    p[z<0]=(1-np.abs(p[z<0,::-1]))*np.sign(p[z<0])
    d=np.column_stack((p,z))
    return (d/np.linalg.norm(d,axis=1)[:,None]).astype("f")

def prefix_difference(a,b,lo,end,first):
    # A compact lobe need not start or end on a 32-bit word boundary.
    mismatch=0
    while lo<end:
        width=min(32-lo%32,32-first%32,end-lo)
        bits=np.uint32((1<<width)-1)
        x=a[:,lo//32,:]>>np.uint32(lo%32)
        y=b[:,first//32,:]>>np.uint32(first%32)
        mismatch+=int(np.bitwise_count((x^y)&bits).sum())
        lo+=width
        first+=width
    return mismatch

def verify(case):
    src=grid(case,32)
    data=[masks(grid(case,n),n) for n in sizes]
    count=len(data[0])
    vmat=Path(str(src)+".vmat")
    records=np.memmap(vmat,"<u4","r",offset=80,shape=(count,3))
    lobes=np.memmap(vmat,"<f4","r",offset=80+12*count).reshape(-1,11)
    directions=centers()
    counts=np.bitwise_count(records[:,1])
    np.testing.assert_array_equal(records[:,1],data[0][:,-1]&255)
    summary=dict(grid=case,records=count,lobes=len(lobes),eight_lobe_records=int((counts==8).sum()))
    for n,a in zip(sizes,data):
        path=grid(case,n)
        info=read(path.parent/"bake.json")
        if n>32:
            assert info["material_equal"] and info["geometry_equal"]
        np.testing.assert_array_equal(a[:,-1],data[0][:,-1])
        summary[f"vbm_bytes_{n}"]=Path(str(path)+".vbm").stat().st_size
        summary[f"total_bytes_{n}"]=sum(Path(str(path)+s).stat().st_size for s in ("",".vmat",".vbm"))
        summary[f"invalid_lobes_{n}"]=len(lobes)-int(np.bitwise_count(a[:,-1]>>8).sum())
    missing=np.zeros(3,dtype=np.int64)
    missing8=np.zeros_like(missing)
    front_count=front8=0
    check_bits=mismatch=0
    for l in range(1,9):
        indices=np.flatnonzero(counts==l)
        for i in range(0,len(indices),8192):
            idx=indices[i:i+8192]
            blocks=[a[idx,:-1].reshape(len(idx),-1,16) for a in data]
            for k in range(l):
                valid=(data[0][idx,-1]&(1<<(8+k)))!=0
                for j,n in enumerate(sizes[:-1]):
                    lo,end=n*k//l,n*(k+1)//l
                    mismatch+=prefix_difference(blocks[j],blocks[j+1],lo,end,sizes[j+1]*k//l)
                    check_bits+=16*(end-lo)*int(valid.sum())
                rows=records[idx,0]+k
                front=((lobes[rows,1:4]@directions.T)>1e-5)&valid[:,None]
                front_count+=int(front.sum())
                if l==8:front8+=int(front.sum())
                for j,n in enumerate(sizes):
                    lo,end=n*k//l,n*(k+1)//l
                    union=np.zeros((len(idx),16),np.uint32)
                    for w in range(lo//32,(end-1)//32+1):
                        left=max(0,lo-32*w)
                        right=min(32,end-32*w)
                        union|=blocks[j][:,w,:]&np.uint32((1<<right)-(1<<left))
                    num=int(np.count_nonzero(front & (union==0)))
                    missing[j]+=num
                    if l==8:missing8[j]+=num
    summary.update(checked_valid_bits=check_bits,bit_mismatches=mismatch,front=front_count,front_eight=front8)
    for j,n in enumerate(sizes):
        summary[f"missing_{n}"]=int(missing[j])
        summary[f"missing_eight_{n}"]=int(missing8[j])
    print(case,"mismatches",mismatch,"missing / valid front",missing/front_count,"8-lobe",missing8/front8,flush=True)
    assert mismatch==0 and np.all(np.diff(missing)<=0)
    return summary

if __name__=="__main__":
    out.mkdir(exist_ok=True,parents=True)
    write(out/"grids.json",[verify(case) for case in jobs])
