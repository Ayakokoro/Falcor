"""Additional uncalibrated oblique flights, all with both ends inside the volume.

The front and back intervals are of unequal lengths. This is independent of
the cut-face test and the axis-wise calibration set. No endpoints are shared
across the three held-out lengths.
"""
import numpy as np
from Rays import Probe, OUT


def main():
    w=128
    probe=Probe()
    rng=np.random.default_rng(991873)
    uv=np.indices((w,w))[::-1].reshape(2,-1).T
    specs=[(1.33,202.),(4.8,74.),(9.2,312.)]
    rays,labels=[],[]
    for j,(pol,az) in enumerate(specs):
        for k,length in enumerate((177.,303.,451.)):
            angle,phi=np.radians([pol,az+11*k])
            v=np.array([np.sin(angle)*np.cos(phi),np.sin(angle)*np.sin(phi),
                        np.cos(angle)*(-1.)**(j+k)])
            d=np.broadcast_to(v,(w*w,3))
            u=np.column_stack(((uv+rng.random(uv.shape))/w,np.full(w*w,.24+.2*k)))
            # Keep clear of all six cut faces. Planes begin and end inside.
            o=2.+np.maximum(0.,-length*d)+u*(496.-length*abs(d))
            assert min(o.min(),(o+length*d).min())>=2.
            assert max(o.max(),(o+length*d).max())<=498.
            first=length*(.37 if (k+j)%2 else .62)
            b=o+first*d
            p=probe(o,d)
            q=probe(b,d)
            for part,start,t,h in [('L',o,p,first),('R',b,q,length-first),('LR',o,p,length)]:
                rays.append(np.column_stack((start,d,np.full(w*w,h),t)))
                labels.append(f'interior{j}_{int(length)}_{part}')
            np.testing.assert_array_equal((p>first)&(q>length-first),p>length)
            print(labels[-1],np.mean(p>length),flush=True)
    np.savez(OUT/'interior.npz',rays=np.asarray(rays,'f'),keys=labels,width=w)


if __name__=='__main__':
    main()
