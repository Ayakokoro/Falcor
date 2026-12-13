"""Use the Include list of one M1 PBRT file for both the reference and Mogwai."""
import json
import os
from pathlib import Path
import re
import runpy
import shutil

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
ASSETS = Path(os.environ.get("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
CONFIG = ASSETS / "m1-forest-subset.pbrt"
OUT = ROOT / "subset/M1"
REFINED = ROOT / "refined/M1-AB/scene-refined.json"
LIBRARY = 'Include "isBayCedarA1/objects.pbrt"'
TEMPLATE = '''Include "materials.pbrt"

# M1 geometry. Toggle whole Include lines with # and reopen open_subset.py.
Include "isMountainA/isMountainA.pbrt"
Include "isMountainB/isMountainB.pbrt"
Include "isCoastline/isCoastline.pbrt"
# Object definitions used by isDunesB. This does not place the BayCedar scene.
Include "isBayCedarA1/objects.pbrt"
Include "isDunesB/isDunesB.pbrt"
# Include "isPalmRig/isPalmRig.pbrt"
Include "osOcean/osOcean.pbrt"
'''


def lighting():
    source = ROOT / "comparison/M1-wide-1024spp/m1.pbrt"
    header, marker, _ = source.read_text(encoding="utf-8-sig").partition("# Geometry is supplied")
    if not marker or not header.rstrip().endswith("AttributeEnd"):
        raise ValueError(f"Unexpected M1 camera and lighting in {source}")
    return header


def stock_header(header):
    # The stock path integrator counts entering/exiting water as bounces.
    # The project reference and Falcor count the diffuse interaction separately.
    return header.replace('Integrator "path" "integer maxdepth" [ 1 ]',
                          '# Stock PBRT counts both water crossings in the path depth.\n'
                          'Integrator "path" "integer maxdepth" [ 3 ]')


def selection(text, header):
    # Only the known M1 geometry section is configurable. Arbitrary PBRT
    # transforms, materials or cameras cannot be applied to these baked grids.
    def active(s):
        return [line for raw in s.splitlines() if (line := raw.partition("#")[0].strip())]
    # Stock PBRT needs the generated constant-texture replacements. The
    # matching project PBRT and Falcor inputs already use this fallback.
    text = text.replace('Include "' + (OUT / "stock").as_posix() + '/', 'Include "')
    lines, fixed = active(text), active(stock_header(header)) + ['Include "materials.pbrt"']
    if lines[:len(fixed)] != fixed:
        raise ValueError("Keep the M1 camera, light and materials unchanged for the paired scene.")
    parts = []
    library = False
    for line in lines[len(fixed):]:
        if line == LIBRARY and not library:
            library = True
            continue
        match = re.fullmatch(r'Include\s+"(isMountainA|isMountainB|isDunesB|isCoastline|isPalmRig|osOcean)/\1\.pbrt"', line)
        if not match or match[1] in parts:
            raise ValueError(f"Unknown or duplicate M1 entry: {line}")
        name = match[1]
        if name == "isDunesB" and not library:
            raise ValueError(f"isDunesB needs {LIBRARY} first")
        if name == "isMountainB" and "isMountainA" not in parts:
            raise ValueError("isMountainB needs the object definitions from isMountainA first")
        parts.append(name)
    if not set(parts) - {"osOcean"}:
        raise ValueError("The voxel pass requires at least one land component")
    return parts


def filtered_scene(scene, parts):
    # The two new blocks and the punched coarse grid form one component.
    keep = {}
    grids = []
    for old, item in enumerate(scene["prototypes"]):
        name = Path(item["file"]).stem
        component = "isMountainB" if name in ("mountainB-A", "mountainB-B") else name
        if component in parts:
            keep[old] = len(grids)
            grids.append(item)
    expected = set(parts) - {"osOcean"}
    if "isMountainB" in expected:
        expected.update(("mountainB-A", "mountainB-B"))
    if sorted(Path(p["file"]).stem for p in grids) != sorted(expected):
        raise ValueError("Incomplete or duplicate M1 grid set")
    instances = [dict(item, prototype=keep[item["prototype"]]) for item in scene["instances"]
                 if item["prototype"] in keep]
    if {i["prototype"] for i in instances} != set(range(len(grids))):
        raise ValueError("Missing M1 placement")
    result = dict(scene, prototypes=grids, instances=instances)
    if "osOcean" not in parts:
        result.pop("ocean", None)
    elif result["ocean"]["eta"] != 1.1:
        raise ValueError("The M1 reference uses ocean eta 1.1")
    return result


def variant_scene(scene, parts, variant):
    if variant not in ("subset", "leaf", "detail"):
        raise ValueError(f"Unknown M1 version {variant}")
    if variant == "subset":
        return scene
    # This view puts DunesB's finest cells at 0.94 pixels. Keep the other
    # components on the normal LOD rule, even for the leaf-only comparison.
    corner = ROOT / "refined/M1-corner"
    for grid in scene["prototypes"]:
        name = Path(grid["file"]).stem
        if name == "isDunesB":
            grid["maxLODLevel"] = 0
        if variant == "detail" and name == "isMountainB":
            grid["file"] = (corner / "coarse/isMountainB.bin").as_posix()
    if variant == "detail" and "isMountainB" in parts:
        for name in ("C", "D", "E"):
            grid = corner / name / f"mountainB-{name}.bin"
            scene["instances"].append({"prototype": len(scene["prototypes"])})
            scene["prototypes"].append({"file": grid.as_posix()})
    return scene


def prepare(variant="subset"):
    header = lighting()
    parts = selection(CONFIG.read_text(encoding="utf-8-sig"), header)
    scene = filtered_scene(json.loads(REFINED.read_text(encoding="utf-8-sig")), parts)
    scene = variant_scene(scene, parts, variant)
    entries = []
    for part in parts:
        (ASSETS / part / (part + ".pbrt")).resolve(strict=True)
        entries.append(str((ROOT / "grids" / part / "source.pbrt").resolve(strict=True)))
    for grid in scene["prototypes"]:
        for suffix in ("", ".vmat", ".meta"):
            Path(grid["file"] + suffix).resolve(strict=True)
    if "ocean" in scene:
        if not Path(scene["ocean"]["directory"]).samefile(ASSETS / "osOcean"):
            raise ValueError("The voxel and PBRT scenes point at different oceans")
    folder = OUT if variant == "subset" else OUT / "detail"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / f"scene-{variant}.json"
    manifest.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    # The project's Embree aggregate receives geometry via MOANA_ENTRIES.
    # Passing the full stock file here would load the same geometry twice.
    if variant == "subset":
        (OUT / "pbrt-entries.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
        (OUT / "reference-header.pbrt").write_text(header, encoding="utf-8")
    print(f"M1 subset: {', '.join(parts)}. {len(scene['prototypes'])} grids.")
    return manifest, parts


def render_reference(parts, spp):
    import subprocess
    import time
    import reference as ref
    exe = ref.base / "build/moana-coast-pbrt/moana-pbrt.exe"
    env = dict(ref.env, MOANA_ENTRIES=str(OUT / "pbrt-entries.txt"))
    log = OUT / f"pbrt-{spp}spp.log"
    frame = OUT / f"pbrt-{spp}spp.pfm"
    args = [exe, "--render-coord-sys", "world", "--nthreads", "30", "--spp", str(spp),
            "--outfile", frame, OUT / "reference-header.pbrt"]
    with log.open("wb") as stream, subprocess.Popen(
            args, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT) as proc:
        while proc.poll() is None:
            if ref.headroom() < 3:
                proc.terminate()
                raise RuntimeError("Less than 3 GiB of free system commit")
            time.sleep(1)
        if proc.returncode:
            raise RuntimeError(f"PBRT failed. See {log}")
    text = log.read_text(errors="replace")
    loaded = [Path(line[8:]).parent.name for line in text.splitlines() if line.startswith("Reading ")]
    if loaded != parts or text.count("PBRT water dielectric eta=1.1") != int("osOcean" in parts):
        raise RuntimeError(f"Unexpected geometry. See {log}")
    rgb = ref.pfm(frame)
    if rgb.shape != (540, 1280, 3) or rgb.max()-rgb.min() < .01:
        raise RuntimeError(f"Invalid image: {frame}")
    exr = frame.with_suffix(".exr")
    subprocess.run([ref.native.with_name("imgtool.exe"), "convert", "--outfile", exr, frame], check=True)
    print(exr)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Prepare stock PBRT texture fallbacks and the entry file")
    parser.add_argument("--render", action="store_true", help="Render with the project's PBRT reference")
    parser.add_argument("--spp", type=int, default=1024)
    parser.add_argument("--variant", choices=("subset", "leaf", "detail"), default="subset")
    args = parser.parse_args()
    if args.spp < 1:
        parser.error("--spp must be positive")
    if args.init:
        from m1_stock import stock_includes
        patched = stock_includes(ASSETS, OUT / "stock", TEMPLATE)
        if not CONFIG.exists():
            with CONFIG.open("x", encoding="utf-8") as f:
                f.write(stock_header(lighting()) + "\n" + patched)
    manifest, parts = prepare(args.variant)
    entry = manifest.with_name(f"open_{args.variant}.py")
    shutil.copyfile(HERE / "open_hybrid.py", manifest.with_name("open_hybrid.py"))
    shutil.copyfile(Path(__file__), entry)
    print(CONFIG, manifest, entry, sep="\n", flush=True)
    if args.render:
        if args.variant != "subset":
            prepare()
        render_reference(parts, args.spp)


if "m" in globals():
    variant = {"open_leaf": "leaf", "open_detail": "detail"}.get(Path(__file__).stem, "subset")
    manifest, _ = prepare(variant)
    runpy.run_path(str(HERE / "open_hybrid.py"),
                   init_globals={"m": m, "moana_forest": True, "moana_subset": manifest})
elif __name__ == "__main__":
    main()
