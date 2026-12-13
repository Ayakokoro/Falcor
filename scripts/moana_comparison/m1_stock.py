"""Generate Ptex-free Include files for stock PBRT without changing the island."""
import mmap
from pathlib import Path
import re


PTEX = re.compile(rb'Texture\s+("[^"]+")\s+"(float|spectrum)"\s+"ptex"[^\n]*\n'
                  rb'[ \t]*"string filename"\s*\[\s*"[^"]+\.ptx"\s*\]')


def fallback(src, dst):
    # Some geometry files have 500+ MiB of inline vertices and only one texture
    # near EOF. Copy byte ranges without decoding or reserializing the meshes.
    with src.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        n = data.find(b'"ptex"')
        if n < 0:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as out:
            start = 0
            while n >= 0:
                first = data.rfind(b"\n", 0, n) + 1
                m = PTEX.search(data, first, min(len(data), n + 1024))
                if not m or m.start() > n:
                    raise ValueError(f"Unrecognized Ptex declaration in {src} at {n}")
                out.write(memoryview(data)[start:m.start()])
                # The CPU loader's default color is float3(0.5), with no displacement.
                params = (b'"spectrum" "constant" "rgb value" [ 0.5 0.5 0.5 ]'
                          if m[2] == b"spectrum" else b'"float" "constant" "float value" [ 0 ]')
                out.write(b"Texture " + m[1] + b" " + params)
                start = m.end()
                n = data.find(b'"ptex"', start)
            out.write(memoryview(data)[start:])
    return True


def stock_includes(assets, cache, text):
    """Redirect only textured leaves and their ancestors. Relative PLY paths
    continue to resolve against the directory of the top-level scene."""
    replacements = {}

    def redirect(source):
        return re.sub(r'((?:Include|Import)\s+")([^"]+)(")',
                      lambda m: m[1] + replacements.get(m[2], m[2]) + m[3], source)

    def register(src, dst):
        replacements[src.relative_to(assets).as_posix()] = dst.resolve(strict=True).as_posix()

    names = ("isMountainB", "isDunesB", "isBayCedarA1", "isPalmRig")
    files = [assets / "materials.pbrt"]
    for name in names:
        files.extend((assets / name).rglob("*_geometry.pbrt"))
    for src in files:
        dst = cache / src.relative_to(assets)
        if src.stat().st_size and fallback(src, dst):
            register(src, dst)
    for name in names:
        for entry in ("objects.pbrt", name + ".pbrt"):
            if name == "isBayCedarA1" and entry != "objects.pbrt":
                continue
            src, dst = assets / name / entry, cache / name / entry
            content = src.read_text(encoding="utf-8")
            changed = redirect(content)
            if changed != content:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(changed, encoding="utf-8")
                register(src, dst)
    return redirect(text)
