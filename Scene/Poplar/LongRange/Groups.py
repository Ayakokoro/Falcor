"""Secondary calibration data. No images or full-thickness curves are used.

The axial directions are now supervised, at lengths distinct from the main
test windows. Report previously unseen directions separately for this fit.
"""
import numpy as np
from scipy.stats import qmc

from Rays import OUT, Probe

LENGTHS=[0,3,9,18,37,59,83,123,171,208,267,343,414,472]


def main():
    probe=Probe()
    groups=[]
    labels=[]
    for axis in range(3):
        for j,d in enumerate(LENGTHS if axis==2 else LENGTHS[:9]):
            unit=qmc.Sobol(4,scramble=True,seed=134431+100*axis+j).random_base2(15)
            v=np.zeros((len(unit),8),float)
            v[:,3+axis]=np.where(unit[:,3]<.5,1.,-1.)
            v[:,:3]=np.floor(unit[:,:3]*500.)+.5
            v[:,axis]=np.floor(unit[:,axis]*(500-d))+.5+d*(v[:,3+axis]<0.)
            v[:,6]=d
            v[:,7]=probe(v[:,:3],v[:,3:6])
            groups.append(v.astype('f'))
            labels.append('XYZ'[axis]+str(d))
    g=np.stack(groups)
    print(g.shape,'axis and length',labels)
    print('survival targets',np.round((g[...,7]>g[...,6]).mean(1),4))
    np.save(OUT/'groups.npy',g)


if __name__=='__main__':
    main()
