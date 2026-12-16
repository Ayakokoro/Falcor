"""Encode a silhouette using only length or only spacing between identical troughs."""
import argparse
import ctypes
import json
import struct
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates

from Fields import HERE, OUT, ROOT, falcor, field, renderer
from Render import png, srgb

DIR = OUT / "stencil"
GAPS = [2, 64]
ELL, N, A = 16., 8, .5


def silhouette():
    # Only use the local Dragon asset as a binary profile for the experiment.
    # This is an orthographic projection of its deterministic negative set.
    if (DIR/"shape.npy").is_file():
        return np.load(DIR/"shape.npy")
    library = ROOT / "build/windows-vs2022/bin/Release/blosc.dll"
    codec = ctypes.CDLL(str(library))
    decode = codec.blosc_decompress_ctx
    decode.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    decode.restype = ctypes.c_int
    with (ROOT / "Scene/DragonGPIS/DragonGPIS.gpis").open("rb") as stream:
        fmt = "<IIf9I11fI"
        data = struct.unpack(fmt, stream.read(struct.calcsize(fmt)))
        assert data[:2] == (0x31535047, 1)
        nx, ny, nz = data[3:6]
        mask = np.zeros((ny,nx), bool)
        for start in range(0, nz, 8):
            x = np.empty((min(nz-start, 8),ny,nx), "<f2")
            n, = struct.unpack("<I", stream.read(4))
            compressed = stream.read(n)
            if len(compressed)!=n or decode(compressed, x.ctypes.data, x.nbytes, 4) != x.nbytes:
                raise ValueError("Invalid Dragon mean grid")
            if not np.isfinite(x).all():
                raise ValueError("Invalid SDF nodes")
            mask |= np.any(np.signbit(x) & (x.view("<u2")!=32768), axis=0)
    y,x = np.where(mask)
    scale = max(np.ptp(x)/474., np.ptp(y)/222.)
    yy,xx = np.mgrid[-128:129, -256:257]
    projection = map_coordinates(mask.astype(float), [yy*scale+.5*(y.min()+y.max()), xx*scale+.5*(x.min()+x.max())],
                                 order=1,mode="constant") > .5
    np.save(DIR/"shape.npy", projection)
    return projection


def bake(length_mask=False):
    DIR.mkdir(parents=True, exist_ok=True)
    shape = silhouette()
    assert .08 < shape.mean() < .7 and shape.shape == (257,513)
    if length_mask:
        # Every column has byte-identical means. The entire image is
        # encoded in the length texture, which is constant along Z.
        z = np.array([8., A]*N + [8.], dtype=np.float16)
        nodes = np.broadcast_to(z[:,None,None],(len(z),*shape.shape))
        lengths = np.where(shape,16.,1.)[None,:,:]
        return field(DIR/"LengthMask.gpis",nodes,1.,lengths,1.,(-256.,-128.,-float(2*N)))
    layers = np.arange(N) - .5*(N-1)
    nodes = np.full((513,*shape.shape), 8., np.float16)
    for k in (0,1):
        for index in (256+layers*GAPS[k]).astype(int):
            nodes[index][shape if k==0 else ~shape] = A
    if not ((nodes==A).sum(axis=0)==N).all():
        raise ValueError("Each column must have exactly eight identical troughs")
    png(np.repeat(shape[::-1,:,None], 3, axis=2).astype(float), DIR/"profile.png")
    return field(DIR/"Stencil.gpis", nodes, 1., ELL, 1., (-256.,-128.,-512.))


def render(args):
    path = DIR/("LengthMask.gpis" if args.length_mask else "Stencil.gpis")
    if not args.reuse:
        path=bake(args.length_mask)
    if args.bake:
        return
    w,h=args.width,args.width//2
    f=falcor()
    app=f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE / "Stencil.pyscene")
    cam=app.scene.camera
    cam.frameHeight=18.
    cam.aspectRatio=2.
    cam.focalLength=73728.
    # Interior pixels have the same entire column for every primary tent ray.
    # Exclude the seam and the outer box. Do not modify the displayed images.
    shape=silhouette()[::-1,:]
    yy,xx=np.mgrid[:h,:w]
    coords=(np.rint((yy+.5)*256/h).astype(int),np.rint((xx+.5)*512/w).astype(int))
    inside,outside=[binary_erosion(grid, np.ones((7,7), bool))[coords] for grid in (shape, ~shape)]
    for method in args.methods:
        d=dict(sdfPrimaryAlbedo=True, sdfGroundEnabled=False, tabulatedOctree=not args.no_tree, tabulatedOctreeSigma=3.)
        if method in ("fast","precise"):
            d["latticeKnotSubdivisions"] = 1 if method=="fast" else 2
        graph, gp=renderer(app, f, path, method, d, accumulate=True)
        t=time.perf_counter()
        tag = ("length-" if args.length_mask else "") + method + ("-full" if args.no_tree else "")
        print("Begin",tag,flush=True)
        for i in range(1,args.spp+1):
            app.frame()
            if i in (args.spp//2, args.spp):
                tr=1.-graph.get_output("Mean.output").to_numpy().copy().reshape(h,w,4)[...,3].astype(float)
                if not (np.isfinite(tr).all() and 0<=tr.min()<.1 and .05<tr.max()<=1.):
                    raise ValueError("Unexpected transmission")
                if i==args.spp//2:
                    half=tr
                print(tag,i,"T",tr[inside].mean(),tr[outside].mean(),"seconds",time.perf_counter()-t, flush=True)
        np.savez_compressed(DIR/(tag+".npz"),T=tr,half=half,spp=args.spp,inside=inside,outside=outside)
        png(np.repeat(srgb(tr)[...,None],3,axis=2),DIR/(tag+".png"))
        stats=dict(method=method, samples=args.spp, width=w, height=h, tree=not args.no_tree)
        if args.timing:
            from Benchmark import time_block
            stats["ms"]=time_block(app,args.timing)
            print(tag,"pass ms",np.median(stats["ms"]),flush=True)
        for label,region in (("inside",inside),("outside",outside)):
            value=tr[region].mean()
            stats[label]=dict(T=value,n=int(region.sum()),half=half[region].mean(),
                              nominal_se=float(np.sqrt(value*(1.-value)/(region.sum()*args.spp))))
        (DIR/(tag+".json")).write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods",nargs="+",choices=("lattice","macro","macro-delta","fast","precise","two"))
    p.add_argument("--spp", type=int, default=512)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--length-mask",action="store_true",help="Vary only ell XY, with identical geometry in every column.")
    p.add_argument("--timing",type=int,default=0)
    p.add_argument("--reuse",action="store_true")
    p.add_argument("--no-tree",action="store_true")
    p.add_argument("--bake",action="store_true")
    args=p.parse_args()
    if args.methods is None:
        args.methods=["lattice","macro","two" if args.length_mask else "fast","macro-delta"]
    if args.length_mask and any(k in ("fast","precise") for k in args.methods):
        p.error("For the XY length texture choose --methods lattice macro macro-delta two.")
    if args.width<512 or args.width%2 or args.spp<2 or args.spp%2 or args.timing<0:
        p.error("Use even samples and an even width >= 512")
    render(args)
