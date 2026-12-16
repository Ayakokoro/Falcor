"""Check the two Falcor primary renders using independent SE samples and conditional integration."""
import argparse
import json
import os
import struct
import subprocess
import time

import numpy as np
from Fields import OUT
from Render import png, srgb


def decode(asset, dest):
    # Read the exact FP16 samples submitted to D3D12. Fields.py writes
    # uncompressed Blosc frames in 8-plane groups.
    with asset.open("rb") as inp, dest.open("wb") as out:
        fmt = "<IIf9I11fI"
        hdr = struct.unpack(fmt, inp.read(struct.calcsize(fmt)))
        nx, ny, nz = hdr[3:6]
        assert (nx,ny,nz)==(293,293,65) and hdr[6:12] == (1,)*6
        assert hdr[0]==0x31535047 and hdr[1]==1
        def read():
            n, version, _, mode, _, count, _, total = struct.unpack("<I4B3I", inp.read(20))
            assert mode == 2 and version==2 and n==total==count+16
            return inp.read(count)
        mean = np.concatenate([np.frombuffer(read(), "<f2") for _ in range(0, nz, 8)]).astype("<f4")
        sigma, = struct.unpack("<f",read())
        ell, = struct.unpack("<f",read())
        assert ell == hdr[16] == hdr[17] and not inp.read(1) and mean.size == nx*ny*nz
        out.write(struct.pack("<3i5d",nx, ny, nz, hdr[15], ell, *hdr[12:15]))
        (mean/sigma).tofile(out)


def main(args):
    folder = OUT / args.tag
    folder.mkdir(exist_ok=True, parents=True)
    stem = OUT / "iris-field.bin"
    decode(OUT / "fields/Iris-0.125.gpis", stem)
    raw = folder/"oracle.bin"
    t = time.perf_counter()
    subprocess.run([str(OUT / "IrisReference.exe"), str(stem), str(raw), str(args.size), str(args.spp)],
                   env=dict(os.environ, OMP_NUM_THREADS=str(args.threads)), check=True)
    T, E2, plain, half = np.fromfile(raw, "<f4").reshape(args.size, args.size, 4).astype(float).transpose(2,0,1)
    assert np.isfinite(T).all() and 0. <= T.min() <= T.max() <= 1.
    np.savez_compressed(folder/"reference.npz", T=T, E2=E2, plain=plain, half=half, spp=args.spp)
    png(srgb(np.repeat(T[...,None],3,axis=-1)), folder/"reference.png")
    cond_var = np.maximum(E2-T*T, 0.) * args.spp/(args.spp-1)
    bern_var = T*(1.-T)+cond_var/args.spp
    change = (T-plain).mean()
    se = np.sqrt(np.maximum(T-E2,0.).mean()/T.size/args.spp)
    metrics = dict(size=args.size, samples=args.spp, seconds=time.perf_counter()-t,
                   transmittance=T.mean(), mean_se=np.sqrt(cond_var.mean()/T.size/args.spp),
                   bernoulli_minus_conditional=-change, paired_se=se,
                   bernoulli_var=bern_var.mean(), integrated_var=cond_var.mean(),
                   variance_factor=bern_var.mean()/cond_var.mean())
    print(metrics)
    if abs(change)>6*se:
        raise RuntimeError("Independent Bernoulli and conditional estimates disagree")
    (folder/"oracle.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="iris")
    parser.add_argument("--size",type=int,default=768)
    parser.add_argument("--spp",type=int,default=256)
    parser.add_argument("--threads",type=int,default=12)
    args=parser.parse_args()
    if args.size < 1 or args.spp < 2 or args.spp%2 or args.threads < 1:
        parser.error("Use a positive image size, even spp and positive thread count")
    main(args)
