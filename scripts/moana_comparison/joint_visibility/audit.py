"""Independent checks of the packed on-disk models and paired-ray observations."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import map_coordinates
root=Path(__file__).resolve().parents[3]/'captures/moana-joint'
src=root/'bake'
out=root/'fit'
stats=json.loads((out/'stats.json').read_text())
N=stats['payloads']
L=stats['lobes']
n=np.fromfile(src/'cluster.bin.vmat','<f4',offset=80+12*N).reshape(-1,11)[:,1:4]
D=np.fromfile(src/'directions.f32','<f4').reshape(5,64,3)
raw=np.load(out/'projected_joint.npy',mmap_mode='r')
near=np.load(out/'near_joint.npy',mmap_mode='r')
den=raw.diagonal(axis1=1,axis2=2)
assert np.isfinite(raw).all() and np.all(raw>=0)
assert np.all(raw<=den[:,:,None]+1.e-6) and np.all(near<=den[:,None,:]+1.e-6)
buf=np.fromfile(out/'gpu.bin','<f4')
q=np.fromfile(out/'shared.u8','u1').reshape(L,4)
e=np.fromfile(out/'double_exp.u8','u1').reshape(L,2)
assert np.array_equal(q,buf[32+L:32+2*L].view('u1').reshape(-1,4))
assert np.array_equal(e,buf[32:32+L].view('u1').reshape(-1,4)[:,:2])
assert np.all(e.astype(int).sum(1)<=255)
c=buf[16:20]+(q/255)*buf[20:24]
lut=np.fromfile(out/'lut.f16','<f2').reshape(32,32,32,4).astype('f')
assert np.isfinite(lut).all() and not lut[0].any()
v=np.clip(n@D[0].T,0,1)
valid=json.loads((src/'verified.json').read_text())
test=[]
for j,angle in enumerate([0,2,5,10,20]):
    joint=near[:,j-1,:] if j else den
    np.testing.assert_allclose(joint.sum(dtype=float)/den.sum(dtype=float),valid['near_visibility'][j],atol=2.e-6)
    u=np.clip(n@D[j].T,0,1)
    x=1-np.cos(np.deg2rad(angle))
    w=den*(v>0)*u
    y=joint/np.maximum(1.e-12,den)
    two=(1.-(e/255)@(-np.expm1(-np.array([4,64])*x)))[:,None]
    coord=np.stack([np.full_like(u,(x/2)**.25),v,u])*31
    pred=np.zeros_like(u)
    for k in range(4):
        pred+=c[:,k,None]*map_coordinates(lut[...,k],coord,order=1,mode='nearest')
    four=np.clip(1.-pred,0,1)
    def avg(x):return float((x*w).sum(dtype=float)/w.sum(dtype=float))
    test.append(dict(angle=angle,bvh=avg(y),exp=avg(two),shared=avg(four),exp_mae=avg(abs(y-two)),shared_mae=avg(abs(y-four))))
    print(test[-1])
assert test[0]['exp_mae']==0 and test[0]['shared_mae']==0
(out/'near.json').write_text(json.dumps(test,indent=2))

# Probe the effect of replacing point normals with their group normal. This
# is a directional geometric diagnostic only. No screen-space weighting,
# external shadow, texture or terrain is included in either estimate.
pts=np.fromfile(src/'samples.bin',dtype=[('n','<f4',(3,)),('m','<u8',(5,))]).reshape(L,128)
E=np.fromfile(src/'eval.bin','u1').reshape(L,128)
directions=np.fromfile(src/'lights.f32','<f4').reshape(4,3)
amp=np.fromfile(src/'cluster.bin.vmat','<f4',offset=80+12*N).reshape(-1,11)[:,0]
w=(E&1)*np.maximum(pts['n']@directions[0],0)
mass=w.sum(1)
w/=np.maximum(mass[:,None],1.e-14)
proj=amp*np.maximum(n@directions[0],0)*(mass>0)
proj/=proj.sum()
probe={}
for j,tag in enumerate(['front','side','back'],1):
    lit=(E>>j)&1
    cos=np.maximum(n@directions[j],0)
    point=proj*(np.maximum(pts['n']@directions[j],0)*w*lit).sum(1)
    probe[tag]=dict(front_and_lit=int(np.count_nonzero((cos>0)&(n@directions[0]>0))),
                    lobe_cosine=float(np.sum(proj*cos*(w*lit).sum(1))),
                    point_cosine=float(point.sum()),
                    fraction_rejected_by_lobe_normal=float(point[cos==0].sum()/point.sum()))
(out/'normal_probe.json').write_text(json.dumps(probe,indent=2))
