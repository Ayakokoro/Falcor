"""PyTorch bindings for CUDA lineal-path simulation. No custom PyTorch ABI."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import torch

from Rays import HERE, OUT


@lru_cache(maxsize=1)
def library():
    source = HERE/'Line.cu'
    if not torch.cuda.is_available():
        raise RuntimeError('Install CUDA-enabled PyTorch and the CUDA toolkit to run the fitter.')
    sm = '%d%d'%torch.cuda.get_device_capability()
    name = 'PoplarLine'+sm+'_'+hashlib.sha256(source.read_bytes()).hexdigest()[:10]
    win = os.name == 'nt'
    binary = OUT/(name+('.dll' if win else '.so'))
    if not binary.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        if win:
            sys.path.insert(0, str(HERE.parents[1]/'MountainCloud'))
            from PrepareTwoScaleCloud import msvc_environment
            sys.path.pop(0)
            compiler, env = msvc_environment()
            flags = ['-ccbin', str(Path(compiler).parent), '-Xcompiler', '/MD,/wd4819']
        else:
            env = os.environ
            flags = ['-Xcompiler', '-fPIC']
        subprocess.run(['nvcc', '-O3', '--shared', '-std=c++17', '-arch=sm_'+sm, *flags,
                        str(source), '-o', binary.name], cwd=OUT, env=env, check=True)
    dll = ct.CDLL(str(binary))
    dll.lineGP.argtypes = [ct.c_void_p]*5 + [ct.c_int, ct.c_int, ct.c_uint, ct.c_int,
                         ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    dll.lineGP.restype = ct.c_int
    return dll


def call(grid, rays, limits, probs, saved, seed, mode, step, upstream=None, grad=None):
    ptr = lambda t: t.data_ptr() if t is not None else None
    err = library().lineGP(*map(ptr, (grid,rays,limits,probs,saved)), grid.shape[-2]-1, len(rays),
                           seed, mode, step, ptr(upstream), ptr(grad),
                           torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f'lineGP failed with CUDA status {err}')


def bounds(grid):
    if grid.ndim==5:
        return torch.cat([bounds(g) for g in grid])
    data = grid.detach().view(-1,8)
    return torch.stack((data.amax(dim=0),data.amin(dim=0)))


class Clear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grid, rays, limits, seed, mode, step, save):
        prob = grid.new_empty((len(rays),4))
        state = grid.new_empty((len(rays),4,10 if mode==5 else 5)) if mode and save else None
        call(grid, rays, limits, prob, state, seed, mode, step)
        if save:
            ctx.save_for_backward(grid, rays, limits, prob, state)
            ctx.info = (seed,mode,step)
        return prob

    @staticmethod
    def backward(ctx, upstream):
        grid, rays, limits, prob, state = ctx.saved_tensors
        grad = torch.zeros_like(grid)
        call(grid, rays, limits, prob, state, *ctx.info, upstream.contiguous(), grad)
        return grad, None, None, None, None, None, None


def clear(grid, rays, mode, seed, step=1., limits=None):
    """[ray, (z,-z,z',-z')] conditional probabilities. The two pairs are independent.

    Grid layout is [z,y,x,8] with u, angle, Q_short.xyz, Q_long.xyz in CT units.
    rays store origin.xyz, unit direction.xyz, segment length and CT first hit.
    Modes 0-4 are Macrofacet, single, nonnegative dual, signed and folded.
    Mode 5 takes a second parameter volume for two extra scales and angles.
    """
    if limits is None:
        limits = bounds(grid)
    n=grid.shape[-2]
    shape=((2,) if mode==5 else ())+(n,n,n,8)
    if (grid.shape!=shape or n<2 or rays.shape!=(len(rays),8)
            or limits.shape!=(4 if mode==5 else 2,8) or mode not in range(6) or step<=0 or len(rays)==0
            or any(t.dtype!=torch.float32 or not t.is_contiguous() or not t.is_cuda or
                   t.device.index!=torch.cuda.current_device() for t in (grid,rays,limits))):
        raise ValueError('Invalid grid, flight, limits, device or sampling settings.')
    return Clear.apply(grid,rays,limits,seed,mode,step,torch.is_grad_enabled() and grid.requires_grad)


if __name__=='__main__':
    print(library())
