"""Fit the paired-ray visibility data. No PBRT pixels, light probes or camera
measurements are used to train either model. All array storage is little endian."""
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np, json,time,hashlib
from pathlib import Path
from scipy.ndimage import map_coordinates

start=time.perf_counter()
repo=Path(__file__).resolve().parents[3]
original=repo/"captures/moana-joint"
case=sys.argv[1] if len(sys.argv)>1 else None
assert case in (None,'greasewood','cypress','moana')
root=repo/'captures/moana-transfer'/case if case else original
src=root/'bake'
out=root/'fit'
out.mkdir(exist_ok=True)
grid=src/'cluster.bin'
N=int(np.fromfile(src/'cluster.bin.vbm','<u4',count=7)[6])
lobes=np.fromfile(src/'cluster.bin.vmat','<f4',offset=80+12*N).reshape(-1,11)
n=lobes[:,1:4]
L=len(n)
S=128
points=np.memmap(src/'samples.bin',mode='r',dtype=[('n','<f4',(3,)),('m','<u8',(5,))],shape=(L,S))
D=np.fromfile(src/'directions.f32','<f4').reshape(5,64,3)
assert np.allclose(np.linalg.norm(n,axis=1),1)
assert np.allclose(np.linalg.norm(D,axis=2),1)
assert np.allclose(np.einsum('adi,di->ad',D[1:],D[0]),np.cos(np.deg2rad([2,5,10,20]))[:,None],atol=1.e-6)
def getmask(i,s):
    a=np.ascontiguousarray(points['m'][i,:,s])
    return np.unpackbits(a.view('u1'),axis=-1,bitorder="little").reshape(-1,S,64).astype('f')
def basis(u,v,x):
    # Dictionary candidates vanish at the diagonal. Learned linear
    # combinations span a common rank-4 subspace in local lobe coordinates.
    g=-np.expm1(-x[...,None]*np.array([4,64,1024],dtype='f'))
    f=np.stack(np.broadcast_arrays(np.ones_like(u),u,v,u*u,u*v,v*v),axis=-1)
    return (g[...,None]*f[...,None,:]).reshape(*f.shape[:-1],18)
def output(name,shape):
    return np.lib.format.open_memmap(out/(name+'.npy'),mode='w+',dtype='<f4',shape=shape)
if case:
    # For a directional source only the three measured columns and the
    # diagonal are needed. For environment lighting retain every direction.
    stride=4096 if case=='moana' else 256
    probes=np.fromfile(src/'lights.f32','<f4').reshape(4,3)
    if case!='moana':
        cfg=json.loads((repo/'build/voxel-area-comparison'/(case+'-64')/'cfg.json').read_text())
        for j,tag in enumerate(['project','side','back'],1):
            np.testing.assert_allclose(probes[j],-np.array(cfg['angles'][tag]),atol=1e-6)
        E=np.memmap(src/'eval.bin',mode='r',dtype='u1',shape=(L,S))
    gpu=np.memmap(out/'gpu.bin',dtype='<f4',mode='w+',shape=(32+L*(2+stride),))
    rows=gpu[32+2*L:].reshape(L,stride)
else:
    J=output('projected_joint',(L,64,64)) # axes lobe,view,light. diagonal is the denominator
    near=output('near_joint',(L,4,64))
# Weighted residual moments for all 4096 pairs, plus 256 narrow-angle pairs.
A=np.empty((L,18,18)); b=np.empty((L,18)); c=np.empty(L); counts=0
x0=1.-D[0]@D[0].T
np.fill_diagonal(x0,0.)
x=np.r_[x0.ravel(),(1.-np.einsum('adi,di->ad',D[1:],D[0])).ravel()].clip(0,2)
# Octahedral cell solid-angle midpoint quadrature, with mean weight one.
omega=np.sum(abs(D[0]),axis=-1)**3
omega/=omega.mean()
for i in range(0,L,40):
    sl=slice(i,min(i+40,L))
    m=getmask(sl,0)
    W=m*np.maximum(points['n'][sl]@D[0].T,0)/S
    W=W.astype('d')
    joint=W.transpose(0,2,1)@m.astype('d')
    den=joint.diagonal(axis1=1,axis2=2)
    assert np.all(joint<=den[:,:,None]+1e-12)
    nr=np.stack([(W*getmask(sl,a)).sum(axis=1) for a in range(1,5)],axis=1)
    if not case:
        J[sl]=joint
        near[sl]=nr
    elif case=='moana':
        rows[sl]=joint.reshape(len(m),-1)
    else:
        hits=np.stack([(E[sl]>>j)&1 for j in [1,2,3]],axis=1)
        columns=hits@W
        assert np.all(columns<=den[:,None,:]+1.e-10)
        rows[sl,:64]=den
        rows[sl,64:]=columns.reshape(len(m),-1)
    if case and i%10000==0:print('Lobes',i,'/',L,flush=True)
    # Importance proportional to visible projected area, incident cosine
    # and solid angle. Each added near-angle ring has one observation per view.
    co=n[sl]@D[0].T
    co2=(n[sl]@D[1:].reshape(-1,3).T).reshape(-1,4,64)
    vo=den*(co>0)*omega[None,:]
    def cat(a,r):
        return np.concatenate((a.reshape(len(m),-1),r.reshape(len(m),-1)),axis=1)
    v=cat(np.broadcast_to(co[:,:,None],joint.shape),np.broadcast_to(co[:,None,:],nr.shape))
    u=cat(np.broadcast_to(co[:,None,:],joint.shape),co2)
    w=cat(vo[:,:,None]*omega[None,None,:],np.broadcast_to(vo[:,None,:],nr.shape))*u.clip(min=0)
    idx,di=np.where(w>0)
    counts+=len(idx)
    # Zero-weight rows never enter the fit, including zero-denominator cases.
    y=1.-cat(joint,nr)[idx,di]/cat(np.broadcast_to(den[:,:,None],joint.shape),np.broadcast_to(den[:,None,:],nr.shape))[idx,di]
    ww=w[idx,di].astype('d')
    H=basis(u[idx,di],v[idx,di],x[di]).astype('d')
    bounds=np.searchsorted(idx,np.arange(len(m)+1))
    for k,(p,q) in enumerate(zip(bounds[:-1],bounds[1:])):
        a=H[p:q]
        wt=ww[p:q]/max(1.e-14,ww[p:q].sum())
        A[i+k]=a.T@(a*wt[:,None])
        b[i+k]=a.T@(wt*y[p:q])
        c[i+k]=wt@(y[p:q]**2)
if not case:
    J.flush()
    near.flush()
print("moments",counts,time.perf_counter()-start,flush=True)

# Solve all faces of a>=0, b>=0, a+b<=1; exact convex two-variable QP.
def fit_exp():
    ix=[0,6]
    G=A[:,ix][:,:,ix]
    z=b[:,ix]
    q=np.linalg.solve(G+1.e-12*np.eye(2),z[...,None])[...,0]
    axis=(z/G.diagonal(axis1=1,axis2=2).clip(min=1.e-12)).clip(0,1)
    t=((z[:,0]-z[:,1]+G[:,1,1]-G[:,0,1])/(G[:,0,0]-2*G[:,0,1]+G[:,1,1]).clip(min=1.e-12)).clip(0,1)
    candidates=np.stack([q,axis*[1,0],axis*[0,1],np.c_[t,1-t]],axis=1)
    err=(candidates*(candidates@G-2*z[:,None,:])).sum(-1)
    err[(q.min(1)<0)|(q.sum(1)>1),0]=np.inf
    return candidates[np.arange(L),np.argmin(err,axis=1)]
def loss(Q):
    return np.sqrt(np.maximum(0.,np.einsum('bi,bij,bj->b',Q,A,Q)-2*(Q*b).sum(1)+c).mean())

def fit_shared():
    # Weighted alternating least squares on the small per-lobe normal equations.
    # Whitening the global Hessian stabilizes the initial PCA.
    reg=A+2.e-5*np.eye(18)
    R=np.linalg.cholesky(reg.mean(0))
    Q=np.linalg.solve(reg,b[...,None])[...,0]
    U=np.linalg.svd(Q@R,full_matrices=False)[2][:4].T
    T=np.linalg.solve(R.T,U)
    def solve(T):
        h=T.T@reg@T
        return np.linalg.solve(h,(b@T)[...,None])[...,0]
    history=[]
    for j in range(9):
        coef=solve(T)
        history.append(float(loss(coef@T.T)))
        if j==8:break
        P=(coef[:,:,None]*coef[:,None,:]).reshape(L,16)
        gram=(reg.reshape(L,-1).T@P).reshape(18,18,4,4).transpose(0,2,1,3).reshape(72,72)
        T=np.linalg.solve(gram+1.e-10*np.eye(72),(b.T@coef).ravel()).reshape(18,4)
        T=np.linalg.solve(R.T,np.linalg.qr(R.T@T)[0])
    # Rotate the shared coordinates in order of energy, preserving predictions.
    U=np.linalg.svd(coef,full_matrices=False)[2].T
    return T@U,coef@U,history
e=fit_exp()
if case:
    frozen=np.load(original/'fit/model.npz')
    T=frozen['T']
    # Use the original Moana basis, ridge and coefficient quantizer unchanged.
    proj=T.T@A@T+2.e-5*(T.T@T)
    coeff=np.linalg.solve(proj,(b@T)[...,None])[...,0]
    hist=[float(loss(coeff@T.T))]
else:
    T,coeff,hist=fit_shared()
assert np.isfinite(coeff).all()
print("shared",hist,flush=True)
# Each model has its own packed bytes. The combined test harness loads both.
qe=np.rint(e*255).astype('u1')
qe[:,1]=np.minimum(qe[:,1],255-qe[:,0])
qe.tofile(out/'double_exp.u8')
lo=coeff.min(0).astype('f')
span=(coeff.max(0)-lo).astype('f')
if case:
    lo,span=frozen['minimum'],frozen['span']
qc=np.rint(255*(coeff-lo)/span).clip(0,255).astype('u1')
qc.tofile(out/'shared.u8')
decoded=lo+qc.astype('f')*span/255
Q2=np.zeros_like(b)
Q2[:,[0,6]]=qe.astype(float)/255
t=np.linspace(0,1,32,dtype='f')
Z,V,U=np.meshgrid(t,t,t,indexing='ij')
lut=(basis(U,V,2*Z**4)@T).astype('<f2')
lut.tofile(out/'lut.f16')
if case:
    assert (out/'lut.f16').read_bytes()==(original/'fit/lut.f16').read_bytes()
    gpu[:32]=0
    gpu[:12]=probes.ravel()
    gpu[12:14]=[L,stride]
    gpu[16:20]=lo
    gpu[20:24]=span
    gpu[24:28]=[864,224,992,320]
    gpu[32:32+L].view('u1').reshape(-1,4)[:,:]=np.pad(qe,((0,0),(0,2)))
    gpu[32+L:32+2*L].view('u1').reshape(-1,4)[:,:]=qc
    gpu.flush()
    stats=dict(case=case,grid=str(grid.resolve()),payloads=N,lobes=L,weighted_pairs=counts,
        hashes={s:hashlib.sha256(Path(str(grid)+s).read_bytes()).hexdigest() for s in ['','.vmat','.vbm','.vpa']},
        fit_seconds=time.perf_counter()-start,exp_weighted_rmse=loss(Q2),shared_weighted_rmse_before_LUT=loss(decoded@T.T),
        frozen_shared_rmse_before_quantization=hist[0],coefficient_clipping_fraction=float(np.mean((coeff<lo)|(coeff>lo+span))),
        frozen_lut_sha256=hashlib.sha256((out/'lut.f16').read_bytes()).hexdigest(),exp_bytes=qe.nbytes,shared_bytes=qc.nbytes)
    (out/'stats.json').write_text(json.dumps(stats,indent=2))
    print(stats)
    sys.exit(0)
np.savez(out/'model.npz',coeff=coeff,minimum=lo,span=span,T=T,beta=[4,64,1024],exp=e)
# Read the separate test probes only after the fit. Fixed-view raw rows are
# retained as float32; no angle fitting, rank reduction or quantization.
E=np.fromfile(src/'eval.bin','u1').reshape(L,S)
lights=np.fromfile(src/'lights.f32','<f4').reshape(4,3)
assert np.array_equal(lights,np.fromfile(root/'lights.f32','<f4').reshape(4,3))
assert np.all((E&1)==((E>>1)&1))
w=(E&1)*np.maximum(points['n']@lights[0],0)
den=w.sum(axis=1)
raw=np.empty((L,67),'f')
for i in range(0,L,128):
    sl=slice(i,i+128)
    raw[sl,:64]=(w[sl,None,:]@getmask(sl,0))[:,0,:]
raw[:,64:]=np.stack([(w*((E>>i)&1)).sum(1) for i in [1,2,3]],axis=1)
raw/=np.maximum(den[:,None],1.e-12)
raw[den<=0]=1.  # explicitly counted bright fallback
raw=np.clip(raw,0,1)
assert np.isfinite(raw).all() and np.allclose(raw[:,64],1.,atol=1.e-5)
header=np.zeros(32,'<f4')
header[:12]=lights.ravel()
header[12]=L
header[16:20]=lo
header[20:24]=span
with (out/'gpu.bin').open('wb') as f:
    header.tofile(f)
    np.ascontiguousarray(np.pad(qe,((0,0),(0,2)))).tofile(f)
    qc.tofile(f)
    raw.tofile(f)
# Check the quantized model at unseen v/light pairs. No image-space weighting.
check={}
for j,tag in enumerate(['front','side','back'],1):
    u=(n@lights[j]).clip(0,1)
    v=(n@lights[0]).clip(0,1)
    a=u*(v>0)*den
    x0=max(0.,1.-float(lights[0]@lights[j]))
    if j==1:x0=0.
    coord=np.stack([np.full(L,(x0/2)**.25),v,u])*31.
    vec=np.stack([map_coordinates(lut[...,i].astype('f'),coord,order=1,mode='nearest') for i in range(4)],axis=1)
    cs=np.clip(1.-(decoded*vec).sum(1),0,1)
    ce=1.-(qe/255)@(-np.expm1(-np.array([4,64])*x0))
    truth=raw[:,63+j]
    def avg(z):return float(np.average(z,weights=a))
    check[tag]=dict(raw=avg(truth),exp=avg(ce),shared=avg(cs),exp_mae=avg(abs(ce-truth)),shared_mae=avg(abs(cs-truth)))
stats=dict(grid=str(grid.resolve()),hashes={s:hashlib.sha256(Path(str(grid)+s).read_bytes()).hexdigest() for s in ['','.vmat','.vbm','.vpa']},
           payloads=N,lobes=L,samples_per_lobe=S,weighted_pairs=counts,fit_seconds=time.perf_counter()-start,
           exp_weighted_rmse=loss(Q2),shared_weighted_rmse_before_LUT=loss(decoded@T.T),
           before_quantization=hist,eval_probes=check,unsupported_front=int(((den==0)&(n@lights[0]>0)).sum()),
           front_lobes=int((n@lights[0]>0).sum()),exp_bytes=int(qe.nbytes),shared_bytes=int(qc.nbytes),lut_bytes=int(lut.nbytes))
(out/'stats.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
