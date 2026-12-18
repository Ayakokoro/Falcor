"""Measure errors inside each payload using three probe lights outside the fit.
View directions and point identities are reused from the fit. Quantizations are
identical to the shader. This is not an image-space or independent-ray estimate."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np, json,csv
from scipy.ndimage import map_coordinates

root=Path(__file__).resolve().parents[3]/'captures/moana-transfer'
def probe(case):
    src=root/case/'bake'
    out=root/case/'fit'
    cfg=json.loads((out/'stats.json').read_text())
    N,L=cfg['payloads'],cfg['lobes']
    directory=np.fromfile(src/'cluster.bin.vmat','<u4',offset=80,count=N*3).reshape(N,3)
    counts=np.bitwise_count(directory[:,1]).astype(int)
    assert counts.sum()==L
    ids=np.repeat(np.arange(N),counts)
    lobes=np.fromfile(src/'cluster.bin.vmat','<f4',offset=80+12*N).reshape(L,11)
    views=np.fromfile(src/'directions.f32','<f4').reshape(5,64,3)[0]
    lights=np.fromfile(src/'lights.f32','<f4').reshape(4,3)[1:]
    assert (lights@views.T).max()<.999999
    header=np.fromfile(out/'gpu.bin','<f4',count=32)
    lut=np.fromfile(out/'lut.f16','<f2').reshape(32,32,32,4).astype('f')
    exp=np.fromfile(out/'double_exp.u8','u1').reshape(L,2)/255.
    coeff=header[16:20]+header[20:24]*np.fromfile(out/'shared.u8','u1').reshape(L,4).astype('d')/255.
    x=(1.-lights@views.T).clip(0.,2.)
    shape=-np.expm1(-x[...,None]*np.array([4.,64.]))
    samples=np.memmap(src/'samples.bin',dtype=[('n','<f4',(3,)),('m','<u8',(5,))],mode='r',shape=(L,128))
    E=np.memmap(src/'eval.bin','u1',mode='r',shape=(L,128))
    data=np.zeros((L,6))
    for start in range(0,L,256):
        sl=slice(start,start+256)
        m=np.unpackbits(np.ascontiguousarray(samples['m'][sl,:,0]).view('u1'),axis=-1,bitorder='little').reshape(-1,128,64)
        w=(samples['n'][sl]@views.T).clip(min=0)*m
        den=w.sum(1)
        exact=np.stack([(E[sl]>>j)&1 for j in (1,2,3)],axis=1)@w
        raw=exact/np.maximum(den[:,None,:],1.e-12)
        n=lobes[sl,1:4]
        u=(n@lights.T).clip(0,1)
        v=(n@views.T).clip(0,1)
        # Area amplitude times projected view cosine and light cosine. Exclude
        # directions without a measured visible sample. Sum within each voxel.
        mass=lobes[sl,0,None,None]*v[:,None,:]*u[:,:,None]
        valid=mass*(den[:,None,:]>0)
        i,j,k=np.where(valid>0)
        coords=31.*np.stack([(x[j,k]*.5)**.25,v[i,k],u[i,j]])
        pred=np.zeros(len(i))
        for r in range(4):
            pred+=coeff[sl][i,r]*map_coordinates(lut[...,r],coords,order=1,mode='nearest')
        a=(1.-pred).clip(0,1)
        b=(1.-(shape[j,k]*exp[sl][i]).sum(1)).clip(0,1)
        wt=valid[i,j,k]
        ref=raw[i,j,k]
        data[sl,0]=mass.sum((1,2))
        for r,z in enumerate([np.ones_like(ref),ref,1.-ref,abs(b-ref),abs(a-ref)],1):
            data[sl,r]=np.bincount(i,weights=wt*z,minlength=len(n))
    vox=np.stack([np.bincount(ids,weights=a,minlength=N) for a in data.T],axis=1)
    valid=vox[:,1]>0
    result={'scene':case,'count':int(valid.sum()),'total':int(N),'no_mass':int((~valid).sum()),
            'missing_mass_fraction':float(1-vox[:,1].sum()/vox[:,0].sum())}
    Q=vox[:,2:]/np.maximum(vox[:,1,None],1e-12)
    for i,name in enumerate(['visibility','off_mae','exp_mae','shared_mae']):
        a=Q[valid,i]
        result[name]=dict(zip(['p50','p90','p95','p99'],np.quantile(a,[.5,.90,.95,.99]).tolist()))
        result[name].update(over_0_1=int((a>.1).sum()),over_0_2=int((a>.2).sum()))
    with (out/'voxel_errors.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['payload','lobes','supported_weight','visibility','off_mae','exp_mae','shared_mae'])
        for i in np.flatnonzero(valid):writer.writerow([i,counts[i],vox[i,1],*Q[i]])
    result.update(exp_worse_than_off=int(((Q[:,2]>Q[:,1]+1.e-7)&valid).sum()),
                  shared_worse_than_off=int(((Q[:,3]>Q[:,1]+1.e-7)&valid).sum()))
    for i,name in [(2,'exp'),(3,'shared')]:
        result[name+'_worse_than_off_by_0_05']=int(np.sum(valid & (Q[:,i]-Q[:,1]>.05)))
    # This partition uses measured probe visibility for diagnosis. It must
    # not be used as a runtime feature or to select per-lobe coefficients.
    low=valid & (Q[:,0]>.95)
    result['low_occlusion']=dict(count=int(low.sum()),mean_off_mae=float(Q[low,1].mean()),
                                  mean_exp_mae=float(Q[low,2].mean()),mean_shared_mae=float(Q[low,3].mean()))
    print(case,result['count'],result['exp_mae'],result['shared_mae'],flush=True)
    return result
if __name__=='__main__':
    results={case:probe(case) for case in ('moana','cypress','greasewood')}
    (root/'voxel_errors.json').write_text(json.dumps(results,indent=2))
