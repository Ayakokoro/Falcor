"""Fit an isotropic one- or two-scale lattice GP to local cloud transmission.

Each voxel has ONE profile for all directions. We test against separate beam
positions and independent GP streams. Leave-axis-out excludes both signs of
the same axis. These are positive-start first flights in individual blocks.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2] / "build/sunrise/two-scale"
# Number of lattice intervals per block. ellShort = 2*width / intervals.
INTERVALS = (4, 6, 8, 10, 12, 13, 16, 20, 24, 32, 40, 48, 64, 80, 96, 104, 128, 160, 192, 256)
AXES = ('x','y','z')


def read(folder, name):
    with np.load(folder/name) as data:
        curves = np.stack([data[f"{sign}_{axis}"] for axis in AXES for sign in ('pos','neg')],axis=-2)
        shape = curves.shape[:3]
        return (curves.reshape(-1,3,2,17),shape,data['distances'],
                (data['mean_density']*data['extinction']).ravel())


def curve_table(archive, width):
    # Survival entries measure the minimum of the whole cubic until that
    # distance. Interpolate CDFs between quarter-knot measurement cuts.
    u, specs = archive['u'], archive['specs']
    table = archive['survival'].astype(np.float64)
    values, params = [], []
    for n in INTERVALS:
        take = 2*specs[:,0] <= n  # longest allowed correlation length = block width
        indices = np.arange(17)*(n/4.)
        lo, frac = indices.astype(int), indices%1.
        local = table[take]
        curves = (1-frac)*local[...,lo]+frac*local[...,np.minimum(lo+1,local.shape[-1]-1)]
        lengths = 2*width/n
        params.append(np.array([(lengths,lengths*r,w) for r,w in specs[take]]))
        values.append(curves)
    return np.concatenate(values), np.concatenate(params), u


def delta(curves):
    # For references this multiplies positive- and negative-face prefixes.
    # The isotropic model has the same curve for both faces.
    return curves[...,0,-1]-curves[...,0,8]*curves[...,1,8]


def features(curves, weight):
    coords = curves[...,1:]
    if weight:
        coords = np.concatenate((coords, (4.*weight*(curves[...,-1]-curves[...,8]**2))[...,None]),axis=-1)
    return coords


def grid_fit(x, table, group, weight):
    # Shortlist nearby profiles, then project onto adjacent mean intervals.
    # Weight 4 makes the additional squared D error equal in scale to the
    # average over 16 nonzero prefix locations.
    idx = np.nonzero(group)[0]
    feats = features(table[idx],weight)
    n = feats.shape[1]
    flat = feats.reshape(-1,feats.shape[-1])
    tree = cKDTree(flat,leafsize=32)
    _, near = tree.query(x,k=12,workers=4)
    s = np.repeat(near//n,2,axis=1)
    left = np.clip(np.repeat(near%n,2,axis=1) - np.tile([0,1],12),0,n-2)
    a = feats[s,left]
    v = feats[s,left+1]-a
    f = np.sum(v*(x[:,None]-a),axis=-1)/np.maximum(1.e-25,np.sum(v*v,axis=-1))
    np.clip(f,0,1,out=f)
    a = table[idx[s],left]
    interp = a+f[...,None]*(table[idx[s],left+1]-a)
    err = ((features(interp,weight)-x[:,None])**2).sum(-1)
    best = np.arange(len(x)),err.argmin(1)
    return idx[s[best]],left[best],f[best]


def optimize_exp(curve):
    # Closed interval golden search over the full-block optical thickness.
    ts = np.arange(1,17)/16
    lo = np.zeros(len(curve))
    hi = np.full(len(curve),64.)
    def loss(t):
        return ((np.exp(-t[:,None]*ts)-curve[:,1:])**2).sum(-1)
    for _ in range(48):
        a = lo+(hi-lo)/3.
        b = hi-(hi-lo)/3.
        move = loss(a)>loss(b)
        lo[move],hi[~move] = a[move],b[~move]
    return np.exp(-(.5*(lo+hi))[:,None]*np.arange(17)/16.)


def statistics(name, method, split, ref, pred, mask, params, width):
    # pred is [voxel,axis,distance], same curve from either face.
    d = delta(ref)
    dm = pred[...,16]-pred[...,8]**2
    cuts = np.r_[1:8,9:16]
    d_all = ref[...,0,-1,None]-ref[...,0,cuts]*ref[...,1,16-cuts]
    dm_all = pred[...,-1,None]-pred[...,cuts]*pred[...,16-cuts]
    rmse = lambda x: float(100.*np.sqrt(np.mean(x**2)))
    err = pred[:,:,None,1:]-ref[...,1:]
    w = mask.sum(axis=1)
    active = w>0
    curve_avg = (err*mask[:,:,None,None]).sum((1,2))[active]/(2*w[active,None])
    strong = (d>.05)&mask
    result = dict(source=name,method=method,split=split,count=mask.sum(),
                  T_pp=rmse(err[mask]),avg_curve_pp=rmse(np.repeat(curve_avg,w[active],axis=0)),
                  end_pp=rmse(err[mask][:,:,-1]),D_ref_pp=100*d[mask].mean(),D_pp=100*dm[mask].mean(),
                  D_RMSE_pp=rmse((dm-d)[mask]),D_other_pp=rmse((dm_all-d_all)[mask]),
                  strong_D_RMSE_pp=rmse((dm-d)[strong]),
                  strong_T_pp=rmse(err[strong]),both_pct='',median_ellS='',median_ellL='',median_w='',
                  avg_intervals='',avg_coefficients_per_knot='')
    if params is not None:
        p = params[active] if split=='all' else params[mask]
        _,short,long,share = p.T
        result.update(both_pct=100.*(share>0).mean(),median_ellS=np.median(short),
                      median_ellL=np.median(long),median_w=np.median(share),
                      avg_intervals=np.mean(2*width/short),
                      avg_coefficients_per_knot=np.mean(11+(share>0)*(12*long/short-1)))
    return result

def experiment(folder,name,models,params,u,variant):
    src, shape, distances, mean_ext = read(folder,name+'_16.npz')
    ref, shape_check, times, _ = read(folder,name+'_ref.npz')
    width = distances[-1]
    assert shape==shape_check and np.array_equal(times,distances)
    assert np.allclose(src[:,:,0,-1],src[:,:,1,-1])
    assert np.allclose(ref[:,:,0,-1],ref[:,:,1,-1])
    mask = (src[:,:,0,-1]>.05)&(src[:,:,0,-1]<.95)
    # All three axes for the block fit. Each of the last three folds leaves
    # out both directions and every prefix of the corresponding test axis.
    d = delta(src)
    axis_mean = src.mean(2)
    train_curve = np.stack([axis_mean.mean(1)]+[np.delete(axis_mean,j,axis=1).mean(1) for j in range(3)])
    train_d = np.stack([d.mean(1)]+[np.delete(d,j,axis=1).mean(1) for j in range(3)])
    flat = train_curve.reshape(-1,17)
    nonvac = (flat[:,-1]<1.-1.e-10)
    target = flat[nonvac]
    extras = train_d.ravel()[nonvac]
    print(name,'voxel-axis pairs',mask.sum(),'active blocks',mask.any(1).sum(),flush=True)
    result = dict(truth=ref.reshape(*shape,3,2,17),mask=mask.reshape(*shape,3),distances=distances)
    rows = []
    def record(method, predicted, selected=None):
        y = predicted.reshape(4,-1,17)
        assert np.all(np.isfinite(y)) and np.all(np.diff(y,axis=-1)<=1.e-8)
        assert np.allclose(y[...,0],1.)
        result[method] = y[0].reshape(*shape,17)
        if selected is not None:
            p = selected.reshape(4,-1,4)
            result['param_'+method] = p[0].reshape(*shape,4)
        for i,key in enumerate(('all','leave_axis')):
            views = np.broadcast_to(y[0,:,None,:],axis_mean.shape) if i==0 else y[1:].transpose(1,0,2)
            theta = None if selected is None else p[0] if i==0 else p[1:].transpose(1,0,2)
            r = statistics(name,method,key,ref,views,mask,theta,width)
            rows.append(r)
            if not i:
                print(f"{method:9s} T {r['T_pp']:.4f} mean curve {r['avg_curve_pp']:.4f}"
                      f" exit {r['end_pp']:.4f} D {r['D_pp']:.4f} D error {r['D_RMSE_pp']:.4f}",flush=True)

    record("mean",np.tile(np.exp(-mean_ext[:,None]*distances),(4,1)))
    best = np.ones_like(flat)
    best[nonvac] = optimize_exp(target)
    record("exp",best)
    single = params[:,2]==0
    full = np.ones_like(single)
    limited = (params[:,1]/params[:,0]<=16.01)&(2*width/params[:,0]<=104.01)
    fixed = np.isclose(2*width/params[:,0],32)&(single | np.isclose(params[:,1]/params[:,0],16))
    for method,group,weight in [('single',single,0), ('equal',params[:,2]==.5,0), ('dual',full,0),
                                ('singleD',single,1), ('dualD',full,1), ('limited',limited,0),
                                ('limitedD',limited,1), ('fixedD',fixed,1)]:
        f = np.column_stack((target[:,1:],4*extras)) if weight else target[:,1:]
        g,i,t = grid_fit(f,models[0],group,weight)
        output = np.ones_like(flat)
        output[nonvac] = (1-t[:,None])*models[1][g,i]+t[:,None]*models[1][g,i+1]
        chosen = np.tile([32.,width/2,width/2,0.],(len(flat),1))
        chosen[nonvac] = np.column_stack((u[i]+t*(u[i+1]-u[i]),params[g]))
        record(method,output,chosen)
    np.savez_compressed(folder/(name+'_fit'+variant+'.npz'), **result)
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT)
    parser.add_argument('--repeat',action='store_true',help='Use the independently sampled repeat test LUT.')
    args = parser.parse_args()
    tag = '_repeat' if args.repeat else ''
    test = 'repeat' if args.repeat else 'test'
    with np.load(args.folder/'filtered_16.npz') as cloud:
        width = cloud['distances'][-1]
    with np.load(args.folder/'lut_train.npz') as train, np.load(args.folder/f'lut_{test}.npz') as check:
        assert train['seed']!=check['seed']
        assert np.array_equal(train['lags_in_ell'],check['lags_in_ell'])
        print('Knots per profile',train['knots'],check['knots'],flush=True)
        lut, params, u = curve_table(train,width)
        measured, p2, u2 = curve_table(check,width)
        assert np.array_equal(params,p2) and np.array_equal(u,u2)
    rows = []
    for asset in ('filtered','raw'):
        rows.extend(experiment(args.folder,asset,(lut,measured),params,u,tag))
    with (args.folder/('metrics'+tag+'.csv')).open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
