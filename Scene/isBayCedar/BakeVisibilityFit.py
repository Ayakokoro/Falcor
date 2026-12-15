"""Rebuild isBayCedar visibility fitting inputs and create Falcor-ready VDBs on Windows."""
import argparse
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build/windows-vs2022"
DEFAULT = ROOT / "build/isBayCedar"
STEPS = {"cedar-fit-385": .5, "step25": .25, "step75": .75, "step100": 1.}


def build_tools(out):
    compile_baker = run_path(str(ROOT / 'Scene/TungstenGPIS/Bake.py'))['compile_baker']
    compile_baker(out, HERE/'CedarField.cpp', 'CedarField.exe')
    cache = (BUILD / 'CMakeCache.txt').read_text(encoding='utf-8').splitlines()
    vs = next(Path(s.split('=',1)[1]) for s in cache if s.startswith('CMAKE_GENERATOR_INSTANCE:'))
    vcvars = (vs/'VC/Auxiliary/Build/vcvars64.bat').resolve(strict=True)
    args = ['cl.exe','/nologo','/std:c++17','/EHsc','/MD','/DNDEBUG','/O2','/openmp',
            '/I'+str(ROOT/'external/include'), str(HERE/'CedarRays.cpp'), '/FeCedarRays.exe']
    subprocess.run(f'call "{vcvars}" && '+subprocess.list2cmdline(args),cwd=out,shell=True,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolution', type=int, choices=(196, 385), default=385,
                        help='Node count per axis of the input foliage bake')
    parser.add_argument('--work',type=Path,help='Defaults to a separate directory for each resolution')
    parser.add_argument('--stage',choices=['all','tools','prepare','fit','publish'],default='all')
    parser.add_argument('--batch',type=int,default=32768)
    args = parser.parse_args()
    n = args.resolution
    folder = 'visibility-fit' if n == 385 else f'visibility-fit-{n}'
    out = (args.work or DEFAULT/folder).resolve()
    out.mkdir(parents=True, exist_ok=True)
    exe = out/'CedarField.exe'
    source = DEFAULT/f'cedar-{n}.vdb'
    env = os.environ.copy()
    env['PATH'] = str(BUILD/'bin/Release')+os.pathsep+env['PATH']

    def run(*command):
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    if args.stage in ('all','tools'):
        build_tools(out)
    if args.stage in ('all','prepare'):
        run(exe,'export',source,out/'base')
        run(out/'CedarRays.exe',HERE/'geometry',out/'base',out/'chords32.f32','32','51257')
    if args.stage in ('all','fit'):
        # PyTorch locates its own CUDA libraries. It does not require Falcor's Python path.
        subprocess.run([sys.executable,'-B',HERE/'FitVisibility.py','--work',out,'--chords','chords32.f32',
                        '--output',out/'full','--epochs','4','--steps','256','--batch',str(args.batch)],check=True)
    if args.stage in ('all','publish'):
        if n != 385:
            run(exe,'apply',source,out/'full/fitted',out/f'cedar-fit-{n}.vdb','.5')
            return
        run(exe,'apply',source,out/'full/shared',out/'pooled.vdb','.5')
        for label,ratio in STEPS.items():
            run(exe,'apply',source,out/'full/fitted',out/(label+'.vdb'),str(ratio))


if __name__ == '__main__':
    main()
