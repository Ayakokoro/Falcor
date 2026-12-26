"""PBRT side of the whole-island Frame 90 equal-quality test (Water D100).

Run with Python 3.14 and OpenEXR. Re-running automatically resumes the sweep.
Each batch shares one world-space Embree aggregate. A batch boundary frees the
environment-light distributions retained by the project PBRT executable.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenEXR

if __package__:
    from . import native_reference as native
else:
    import native_reference as native


OUT = native.REPO / "captures/moana-frame90-equal/pbrt"
EXE = native.REPO / "build/moana-water-pbrt/moana-pbrt.exe"
ENTRIES = OUT / "pbrt-entries.txt"
SEEDS = (0, 38579, 62851)
SPPS = tuple(2**i for i in range(10))
# First verify the full scene with 1 spp, then reuse it for the independent
# reference. The first image is valid as a sample of the 1 spp experiment.
JOBS = [(f"s{seed}/{spp}", spp, seed) for seed in SEEDS for spp in SPPS]
JOBS.insert(1, ("ref", 4096, 312031))


def commit_gib():
    # MEMORYSTATUSEX contains two DWORDs followed by seven ULONGLONGs.
    if os.name != "nt":
        return None
    status = (ctypes.c_uint64 * 8)()
    status[0] = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return round(status[4] / 2**30, 2)


def ensure_input(path, text, validate):
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing input differs from current configuration: {path}")
    elif validate:
        raise FileNotFoundError(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            out.write(text)


def header(job):
    name, spp, seed = job
    text = native.camera("frame90", spp, OUT / f"{name}.pending.exr")
    sampler = f'Sampler "zsobol" "integer pixelsamples" [ {spp} ]'
    if text.count(sampler) != 1:
        raise RuntimeError("Unexpected PBRT sampler in native_reference.camera()")
    return text.replace(sampler, f'{sampler} "integer seed" [ {seed} ]')


def validate_image(path, job, camera):
    name, spp, seed = job
    image = OpenEXR.File(str(path))
    h = image.header()
    rgb = image.channels()["RGB"].pixels
    seconds = float(h["renderTimeSeconds"])
    if (h["samplesPerPixel"] != spp or not np.isfinite(seconds) or seconds <= 0
            or rgb.shape != (native.HEIGHT, native.WIDTH, 3)
            or not np.isfinite(rgb).all() or np.ptp(rgb) < 0.01):
        raise ValueError(f"Invalid render {path}")
    if not np.array_equal(h["dataWindow"], [[0, 0], [native.WIDTH-1, native.HEIGHT-1]]):
        raise ValueError(f"Unexpected crop {path}")
    for key in ("worldToCamera", "worldToNDC", "displayWindow"):
        if not np.array_equal(camera.setdefault(key, h[key]), h[key]):
            raise ValueError(f"Inconsistent {key} in {path}")
    return dict(name=name, file=f"{name}.exr", spp=spp, seed=seed, seconds=seconds,
                meanY=float((rgb.mean(axis=(0, 1), dtype=np.float64) @ [.2126, .7152, .0722])))


def publish(rows, state, **extra):
    status = dict(state=state, total=len(JOBS), completed=len(rows),
                  remainingCommitGiB=commit_gib(), renders=list(rows.values()), **extra)
    temp = OUT / "progress.tmp"
    temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    # A PowerShell progress reader can briefly deny rename on Windows. A
    # telemetry collision must not cancel a long-running reference render.
    for _ in range(20):
        try:
            temp.replace(OUT / "progress.json")
            return
        except PermissionError:
            time.sleep(.05)
    if state == "complete":
        temp.replace(OUT / "progress.json")


def check_log(log, count):
    text = log.read_text(encoding="utf-8", errors="replace")
    if (text.count("Cumulative prototypes") != 20
            or text.count("PBRT water dielectric eta=1.333") != 1
            or text.count("Moana water D: d0=100 ") != 1
            or (count and text.count("Reusing world-space Moana aggregate") != count - 1)):
        raise RuntimeError(f"Unexpected whole-island or Water D configuration in {log}")


def collect(job, camera, rows):
    name = job[0]
    pending = OUT / f"{name}.pending.exr"
    final = OUT / f"{name}.exr"
    row = validate_image(pending, job, camera)
    if final.exists():
        raise FileExistsError(final)
    pending.rename(final)
    rows[name] = row
    print(f"[{len(rows)}/{len(JOBS)}] {name}.exr  {row['seconds']:.3f}s  "
          f"Y={row['meanY']:.6f}  commit free={commit_gib()} GiB", flush=True)


def render(batch, threads, rows, camera):
    dirs = [Path("E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin"),
            native.REPO / "LargeSceneVoxelization/build/Release"]
    env = dict(os.environ, MOANA_ENTRIES=str(ENTRIES), MOANA_PBRT=str(native.PBRT),
               MOANA_WATER_D="1", MOANA_WATER_DISTANCE="100",
               PATH=os.pathsep.join([*map(str, dirs), os.environ["PATH"]]))
    log = OUT / f"batch-{time.time_ns()}.log"
    # No --write-partial-images. PBRT reports renderTimeSeconds for each film.
    # Publishing only each finished EXR keeps intermediate snapshots out of metrics.
    cmd = [EXE, "--render-coord-sys", "world", "--nthreads", str(threads),
           *(OUT / f"{job[0]}.pbrt" for job in batch)]
    print(f"Batch {[job[0] for job in batch]}, log {log}", flush=True)
    with log.open("xb") as stream:
        proc = subprocess.Popen(cmd, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            done = 0
            while proc.poll() is None:
                # Confirm the geometry before accepting the first image. The
                # next-scene log entry may already have appeared by this point.
                while done < len(batch) and (OUT / f"{batch[done][0]}.pending.exr").exists():
                    if done == 0:
                        check_log(log, None)
                    try:
                        collect(batch[done], camera, rows)
                    except (OSError, RuntimeError, ValueError, KeyError):
                        # The writer can still be closing the EXR. Recheck
                        # without suppressing errors after the process exits.
                        break
                    done += 1
                publish(rows, "running", pid=proc.pid, log=log.name,
                        current=batch[done][0] if done < len(batch) else None)
                time.sleep(3)
            if proc.returncode:
                raise RuntimeError(f"PBRT exit code {proc.returncode}, check {log}")
            check_log(log, len(batch))
            for job in batch[done:]:
                collect(job, camera, rows)
        except BaseException as exc:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            publish(rows, "interrupted", log=log.name, error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("Use positive threads and batch size")
    if not EXE.is_file():
        raise FileNotFoundError(EXE)
    ensure_input(ENTRIES, native.geometry(), args.validate_only)
    config = dict(exe=str(EXE), exeModifiedNs=EXE.stat().st_mtime_ns, threads=args.threads,
                  waterD=100, root=str(native.PBRT), camera="frame90", jobs=JOBS)
    ensure_input(OUT / "settings.json", json.dumps(config, indent=2), args.validate_only)
    camera, rows, missing = {}, {}, []
    for job in JOBS:
        name = job[0]
        scene = OUT / f"{name}.pbrt"
        final = OUT / f"{name}.exr"
        pending = OUT / f"{name}.pending.exr"
        if (final.exists() or pending.exists()) and not scene.is_file():
            raise RuntimeError(f"Untracked EXR, missing scene {scene}")
        ensure_input(scene, header(job), args.validate_only)
        if final.exists():
            rows[name] = validate_image(final, job, camera)
        elif args.validate_only:
            raise FileNotFoundError(final)
        elif pending.exists() and not args.prepare_only:
            try:
                collect(job, camera, rows)
            except (RuntimeError, ValueError, KeyError, OSError):
                pending.rename(OUT / f"{name}.incomplete-{time.time_ns()}.exr")
                missing.append(job)
        else:
            missing.append(job)
    print(f"{len(rows)} validated, {len(missing)} pending, free commit {commit_gib()} GiB", flush=True)
    if args.prepare_only:
        return
    for i in range(0, len(missing), args.batch_size):
        render(missing[i:i+args.batch_size], args.threads, rows, camera)
    for spp in SPPS:
        images = [OpenEXR.File(str(OUT / f"s{seed}/{spp}.exr")).channels()["RGB"].pixels for seed in SEEDS]
        if any(np.array_equal(a, b) for i, a in enumerate(images) for b in images[:i]):
            raise RuntimeError(f"Different seeds produced identical images at {spp} spp")
    if not args.validate_only:
        publish(rows, "complete")
    print(f"Validated {len(rows)} images", flush=True)


if __name__ == "__main__":
    main()
