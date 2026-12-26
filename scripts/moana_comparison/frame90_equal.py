"""Run the two full-island sweeps sequentially and record workstation load.

Run from Falcor with a Python installation containing OpenEXR, Pillow, NumPy
and flip-evaluator. The two renderers can also be resumed separately.
"""
import csv
import ctypes
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "captures/moana-frame90-equal"


def sample_load(stage, writer):
    status = (ctypes.c_uint64 * 8)(64)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    try:
        gpu = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"], text=True, timeout=5).splitlines()[0]
        values = [s.strip() for s in gpu.split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        values = [""] * 4
    writer.writerow([datetime.now().astimezone().isoformat(timespec="seconds"), stage,
                     *[round(x / 2**30, 2) for x in status[1:5]], *values])


def run(stage, args):
    recheck = stage == "falcor-recheck"
    renderer = "falcor" if recheck else stage
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", HERE / f"frame90_equal_{renderer}.py", *args]
    print(datetime.now(), "Starting", stage, flush=True)
    with (OUT / "load.csv").open("a", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(["local_time", "stage", "ram_gib", "free_ram_gib", "commit_limit_gib",
                             "free_commit_gib", "gpu", "gpu_pct", "vram_used_mib", "vram_total_mib"])
        sample_load("before_" + stage, writer)
        f.flush()
        process = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, FRAME90_FALCOR_RECHECK=str(int(recheck))))
        while process.poll() is None:
            try:
                process.wait(timeout=5 if recheck else 15)
            except subprocess.TimeoutExpired:
                sample_load(stage, writer)
                f.flush()
        sample_load("after_" + stage, writer)
    print(datetime.now(), stage, "exit", process.returncode, flush=True)
    return process.returncode


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = [sys.executable, "-B", "-X", "utf8", HERE / "frame90_equal_report.py"]
    if sys.argv[1:] == ["--recheck-gpu"]:
        if (OUT / "falcor/status.txt").read_text() != "complete":
            raise RuntimeError("Run the main sweep before repeating the GPU timings.")
        code = run("falcor-recheck", [])
        if code:
            raise SystemExit(code)
        subprocess.run([*report, "--recheck-gpu"], cwd=ROOT, check=True)
        return
    if sys.argv[1:]:
        raise SystemExit("Usage: frame90_equal.py [--recheck-gpu]")
    started = time.monotonic()
    # Keep the CPU render independent of GPU startup or driver errors.
    falcor = run("falcor", [])
    pbrt = run("pbrt", ["--threads", "30", "--batch-size", "6"])
    print(f"Total wall clock including loading: {time.monotonic() - started:.1f} s")
    if falcor or pbrt:
        raise SystemExit(f"Check renderer logs in {OUT} (Falcor={falcor}, PBRT={pbrt})")
    subprocess.run(report, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
