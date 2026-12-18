"""Fit the same constrained two-exponential model as fit.py, streamed by lobe.

The Arcade test runtime needs a single held-out directional-light column.
Two additional, rotated lights and the center view are diagnostics only.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import json, shutil, sys, time, csv
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[3]
point = np.dtype([('n','<f4',3),('bits','<u8',5)])
record = np.dtype([('node','<u4'),('slot','<u4'),('points',point,128),('test','u1',128)])
assert record.itemsize == 6792


def shape(x):
    return -np.expm1(-np.clip(x,0,2)[...,None]*np.array([4.,64.],dtype='f'))


def fit(weights,y,H):
    # Normal equations from the 64x64 full pairs and 4x64 near-angle pairs.
    g = weights @ np.stack([H[:,0]**2,H[:,0]*H[:,1],H[:,1]**2],axis=1)
    A,B,C = g.T
    D,E = ((weights*y)@H).T
    inv = 1/np.maximum(A*C-B*B,1e-20)
    t = np.clip((D-E+C-B)/np.maximum(A-2*B+C,1e-20),0,1)
    p = np.stack([(C*D-B*E)*inv,(D/np.maximum(A,1e-20)).clip(0,1),0*t,t],1)
    q = np.stack([(A*E-B*D)*inv,0*t,(E/np.maximum(C,1e-20)).clip(0,1),1-t],1)
    score = (A[:,None]*p+2*B[:,None]*q-2*D[:,None])*p+(C[:,None]*q-2*E[:,None])*q
    score[(p<0)|(q<0)|(p+q>1)] = np.inf
    idx=np.arange(len(t)),score.argmin(1)
    u=np.rint(255*np.stack([p[idx],q[idx]],1)).astype('u1')
    u[:,1]=np.minimum(u[:,1],255-u[:,0])
    return u


def run(size):
    start=time.perf_counter()
    job=repo/'captures/arcade-joint'/str(size)
    src=job/'bake'
    out=job/'fit'
    out.mkdir(exist_ok=True)
    report=json.loads((src/'verified.json').read_text())
    N,L=report['nodes'],report['lobes']
    table=np.fromfile(src/'cluster.bin.vmat','<u4',offset=80,count=3*N).reshape(N,3)
    params=np.fromfile(src/'cluster.bin.vmat','<f4',offset=80+12*N).reshape(L,11)
    samples=np.memmap(src/'samples.bin',mode='r',dtype=record)
    sel=1<<samples['slot']
    masks=table[samples['node'],1]
    assert np.all(sel&masks)
    ids=table[samples['node'],0]+np.bitwise_count((sel-1)&masks)
    assert len(np.unique(ids))==len(samples)==report['nontrivial_lobes'] and ids.max()<L
    D=np.fromfile(src/'directions.f32','<f4').reshape(5,64,3)
    lights=np.fromfile(src/'lights.f32','<f4').reshape(4,3)
    assert (D.reshape(-1,3)@lights.T).max()<.999999
    v=D[0]
    omega=np.sum(abs(v),axis=1)**3
    omega/=omega.mean()
    x=1-v@v.T
    np.fill_diagonal(x,0.)
    H=shape(np.r_[x.ravel(),(1-np.einsum('adi,di->ad',D[1:],v)).ravel()]).astype('d')
    at_center=shape(1.-lights[0]@lights[1])
    gpu=np.memmap(out/'gpu.bin',dtype='<f4',mode='w+',shape=(32+130*L,))
    gpu[:32+2*L]=0
    gpu[:12]=lights.ravel()
    gpu[12:14]=[L,128]
    rows=gpu[32+2*L:].reshape(L,128)
    # Identity lobes evaluate to one for every query, including empty support.
    rows[:]=1
    coef=np.zeros((L,2),'u1')
    audit=np.zeros((len(samples),8),dtype='f')
    for i in range(0,len(samples),128):
        sl=slice(i,i+128)
        rec=samples[sl]
        dst=ids[sl]
        n=params[dst,1:4]
        def hits(k):
            bits=np.ascontiguousarray(rec['points']['bits'][:,:,k])
            return np.unpackbits(bits.view('u1'),axis=1,bitorder='little').reshape(-1,128,64)
        m=hits(0).astype('d')
        normals=rec['points']['n']
        W=m*(normals@v.T).clip(min=0)/128
        joint=W.transpose(0,2,1)@m
        den=W.sum(1)
        near=np.stack([(W*hits(a)).sum(1) for a in range(1,5)],1)
        co=n@v.T
        co2=(n@D[1:].reshape(-1,3).T).reshape(-1,4,64)
        wo=den*(co>0)*omega
        wi=co.clip(min=0)*omega
        def cat(a,b):
            return np.concatenate([a.reshape(len(m),-1),b.reshape(len(m),-1)],axis=1)
        weights=cat(wo[:,:,None]*wi[:,None,:],wo[:,None,:]*co2.clip(min=0))
        inv=1/np.maximum(den,1e-20)
        y=1-cat(joint*inv[:,:,None],near*inv[:,None,:])
        u=fit(weights,y,H)
        coef[dst]=u
        # No held-out observation is used in the above fit.
        emit=rec['test']
        test=((emit[:,None,:]>>np.arange(1,4,dtype='u1')[None,:,None])&1)
        col=test[:,:1]@W
        rows[dst,:64]=den
        rows[dst,64:]=col[:,0,:]
        assert np.all(col[:,0,:]<=den+1e-9)
        w=((emit&1)*(normals@lights[0]).clip(min=0)).astype('d')
        total=w.sum(1)
        neff=np.minimum(128,total**2/np.maximum(1e-16,(w*w).sum(1)))
        truth=((test@w[:,:,None])[:,:,0]/np.maximum(total[:,None],1e-16)).clip(0,1)
        pred=1.-(u/255)@at_center
        audit[sl,:3]=truth
        audit[sl,3]=pred
        audit[sl,4]=neff
        audit[sl,5]=(n@lights.T).min(1)
        audit[sl,6]=total/128
        audit[sl,7]=params[dst,0]
        if i%16384==0: print(size,i,len(samples),flush=True)
    gpu[32:32+L].view('u1').reshape(-1,4)[:,:2]=coef
    gpu.flush()
    coef.tofile(out/'double_exp.u8')
    shutil.copyfile(repo/'captures/moana-joint/fit/lut.f16',out/'lut.f16')
    # Exclude weak, nearly tangential and shadowed-out observations from the
    # azimuth stress test. Only lobes with a blocked sample in the bake stream.
    good=(audit[:,4]>=64)&(audit[:,5]>=.2)&(audit[:,7]>=.01)
    delta=np.ptp(audit[:,:3],1)
    error=np.abs(audit[:,:3]-audit[:,3:4]).max(1)
    selected=np.flatnonzero(good)
    ranked=selected[np.argsort(-delta[selected])]
    with (out/'azimuth.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['payload','source_lobe','range','max_error','v0','v90','v180','exp','effective_points','min_cos','mass','lobe_weight'])
        for i in ranked:
            wr.writerow([samples[i]['node'],samples[i]['slot'],delta[i],error[i],*audit[i]])
    report.update(seconds_fit=time.perf_counter()-start,nonzero_coeff_lobes=int(np.any(coef,axis=1).sum()),
                  azimuth_lobes=len(selected),azimuth_nodes=int(len(np.unique(samples['node'][good]))),
                  over_025=int(np.sum(good&(delta>.25))),over_05=int(np.sum(good&(delta>.50))),
                  over_05_nodes=int(len(np.unique(samples['node'][good&(delta>.50)]))),
                  range_quantiles=np.quantile(delta[good],[.5,.9,.95,.99,1.]).tolist())
    (out/'stats.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    for s in sys.argv[1:]:
        run(int(s))
