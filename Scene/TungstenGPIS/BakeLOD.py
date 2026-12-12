"""Generate point and statistical LODs from the original Dragon and ChessSet GPIS files."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from Bake import BUILD, ROOT, compile_baker
from CheckLOD import FILE, OBJECT, SIZE

SCENES = ("ChessSet", "DragonGPIS")
OUT = ROOT / "build/TungstenGPIS/lod"


def projection_control(folder, level):
    """Isolate mean projection by pairing its original FP16 bytes with the point-sampled prior."""
    prefix = folder / f"L{level}"
    with open(f"{prefix}-point.gpis", "rb") as point, open(f"{prefix}-variance.gpis", "rb") as fitted, \
            open(f"{prefix}-project.gpis", "wb") as control:
        header = point.read(FILE.size)
        if fitted.read(FILE.size) != header:
            raise ValueError("Mismatched LOD scenes")
        control.write(header)
        for _ in range(FILE.unpack(header)[1]):
            headers = [stream.read(OBJECT.size) for stream in (point, fitted)]
            control.write(headers[0])
            shapes = [OBJECT.unpack(h)[:9] for h in headers]
            if shapes[0][:3] != shapes[1][:3]:
                raise ValueError("Mismatched projected mean dimensions")
            for channel in range(3):
                for i, stream in enumerate((point, fitted)):
                    for _ in range(0, shapes[i][3 * channel + 2], 8):
                        size = stream.read(SIZE.size)
                        n, = SIZE.unpack(size)
                        if i == int(channel == 0):
                            data = stream.read(n)
                            if len(data) != n:
                                raise ValueError("Incomplete LOD channel")
                            control.write(size)
                            control.write(data)
                        else:
                            stream.seek(n, 1)
        trailer = point.read()
        if trailer != fitted.read() or not trailer.startswith(b"CLIP"):
            raise ValueError("Mismatched LOD clipping domains")
        control.write(trailer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--levels", type=int, nargs="+", choices=range(1, 5), default=[4, 3, 2, 1])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = str(BUILD / "bin/Release") + os.pathsep + env["PATH"]
    exe = compile_baker(OUT, "BakeLOD.cpp", "BakeLOD.exe")
    for name in args.scene:
        source = ROOT / "Scene" / name / (name + ".gpis")
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        print(source, flush=True)
        with tempfile.TemporaryDirectory(dir=dest) as work:
            subprocess.run([exe, source, work, *map(str, args.levels)], check=True, env=env)
            for level in args.levels:
                projection_control(Path(work), level)
            for asset in Path(work).glob("*.gpis"):
                asset.replace(dest / asset.name)
        print("Wrote", dest, flush=True)


if __name__ == "__main__":
    main()
