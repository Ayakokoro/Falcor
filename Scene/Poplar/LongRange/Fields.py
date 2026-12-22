"""Read and write the all-active Poplar JGP1 parameter volumes."""
import ctypes as ct
import json
import struct
import sys

import numpy as np

from Rays import HERE, ROOT, OUT

sys.path.insert(0,str(ROOT/'scripts'))
import JointGPIS as joint
sys.path.pop(0)

LOCAL = HERE.parent
META = json.loads((LOCAL/'Bake.json').read_text(encoding='utf8'))
ALBEDO = np.asarray([.65,.46,.26])


def local(kind,n):
    """ZYX array of u, angle and two precision diagonals in inverse square um."""
    dll = ct.CDLL(str(joint.BIN/('blosc.dll' if sys.platform=='win32' else 'libblosc.so')))
    dll.blosc_decompress_ctx.argtypes = ct.c_char_p,ct.c_void_p,ct.c_size_t,ct.c_int
    with (LOCAL/f'{kind}-{n}.gpis').open('rb') as f:
        unpack = lambda fmt:fmt.unpack(f.read(fmt.size))
        tag,count,_ = unpack(joint.FILE)
        obj = unpack(joint.OBJECT)
        active,*_ = unpack(joint.JOINT)
        assert tag==b'JGP1' and count==1 and obj[:3]==(n+1,)*3 and active==(n+1)**3

        def frames(count,size):
            dest = np.empty((count,size),np.float32)
            for start in range(0,count,joint.CHUNK):
                part = dest[start:start+joint.CHUNK]
                blob = f.read(struct.unpack('<I',f.read(4))[0])
                if dll.blosc_decompress_ctx(blob,part.ctypes.data,part.nbytes,1)!=part.nbytes:
                    raise IOError('Cannot decode the Poplar field')
            return dest

        full = np.ones((n+1,)*3,bool)
        pages,order = joint.directory(full,~full)
        np.testing.assert_array_equal(pages,frames(len(pages),5).view(np.uint32))
        compressed = frames(active,16)
        g = np.empty_like(compressed)
        g[order] = compressed
        assert not g[:,[7,11,12,13,14,15]].any() and np.allclose(g[:,1],.002)
        arr = np.column_stack((g[:,0]/g[:,1],g[:,2],g[:,4:7]/250000.,g[:,8:11]/250000.))
        return arr.reshape((*full.shape,8))


def export(grid,path):
    n = len(grid)-1
    g = grid.reshape(-1,8)
    params = np.zeros((len(g),14),'f')
    params[:,0] = .002
    params[:,1] = g[:,1]
    params[:,2:5] = 250000.*g[:,2:5]
    params[:,8:11] = 250000.*g[:,5:8]
    rgb = np.zeros((len(g),36),'f')
    rgb[:,:3] = ALBEDO
    rgb[:,3:6] = np.log(ALBEDO/(1.-ALBEDO))
    return joint.write_grid(path,[-.5]*3,1./n,grid[...,0]/500.,
                            (np.arange(len(g)),params,rgb))


if __name__=='__main__':
    for n in (8,16,32):
        for k in ('macro','single','dual'):
            a=local(k,n)
            print(k,n, a.shape, a[...,0].min(), a[...,0].max())
