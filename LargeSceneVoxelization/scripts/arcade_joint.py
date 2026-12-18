"""Arcade fixed-direction study. Build in VS x64 and bake 256 and/or 512."""
from pathlib import Path
import os, sys, json, time, hashlib, subprocess, re
import numpy as np
from joint_bvh import build, repo

work = repo / 'build/arcade-joint'
study = repo / 'captures/arcade-joint'


def unit(x):
    return x / np.linalg.norm(x)


def run(n):
    assert n in (256, 512)
    out = study / str(n) / 'bake'
    out.mkdir(exist_ok=True, parents=True)
    done = out/'verified.json'
    if done.exists():
        print(done.read_text())
        return
    base = repo/'resource/comparison_bakes/ProjectedAreaVisibility/Arcade'/str(n)
    original = json.loads((base/'bake.json').read_text())
    args = original['command'].copy()
    assert hashlib.sha256(Path(args[1]).read_bytes()).hexdigest() == original['model_sha256']
    cfg = json.loads((repo/'build/voxel-area-comparison'/('arcade-256' if n==256 else 'arcade-di')/'cfg.json').read_text())
    cam = cfg['camera']
    v = unit(np.subtract(cam['position'],cam['target']))
    light = unit(-np.array(cfg['angles']['project']))
    # Test lights are excluded from the fit. Rotate around v, holding v.l fixed.
    axial = (light@v)*v
    test = np.array([v, light, axial+np.cross(v,light), 2*axial-light])
    np.testing.assert_allclose(test[1:]@v, light@v)
    test.astype('<f4').tofile(out/'lights.f32')
    args[0] = str(work/'ArcadeBake.exe')
    args[args.index('-o')+1] = str(out/'cluster.bin')
    args[args.index('--projection-backend')+1] = 'cpu'
    args[args.index('--tmp-dir')+1] = str(out/'scratch')
    command = out/'command.json'
    logfile = out/'bake.log'
    complete = re.search(r'Voxelization completed in ([0-9.]+)s',logfile.read_text(errors='replace')) if logfile.exists() else None
    if complete and command.exists() and json.loads(command.read_text())==args:
        elapsed = float(complete[1])
    else:
        command.write_text(json.dumps(args,indent=2))
        print('Baking',n,flush=True)
        start = time.perf_counter()
        with logfile.open('wb') as log:
            subprocess.run(args,cwd=repo,check=True,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,LSV_JOINT_DIRECTORY=str(out)))
        elapsed = time.perf_counter()-start
    nodes = np.fromfile(out/'nodes.bin','<u4').reshape(-1,3)
    nodes = nodes[np.argsort(nodes[:,0])]
    N = len(nodes)
    np.testing.assert_array_equal(nodes[:,0], np.arange(N))
    np.testing.assert_array_equal(np.fromfile(base/'Arcade.bin','<u4',count=9),
                                  np.fromfile(out/'cluster.bin','<u4',count=9))
    table = np.fromfile(out/'cluster.bin.vmat','<u4',offset=80,count=3*N).reshape(-1,3)
    np.testing.assert_array_equal(table[:,1],nodes[:,1])
    assert N == original['records']
    L = int(np.bitwise_count(table[:,1]).sum())
    assert (out/'cluster.bin.vmat').stat().st_size == 80+12*N+44*L
    S,rem = divmod((out/'samples.bin').stat().st_size, 8+128*53)
    assert not rem and 0<S<=L
    report = dict(n=n,seconds=elapsed,nodes=N,lobes=L,nontrivial_lobes=S,
                  single_polygon_nodes=int((nodes[:,2]==1).sum()),
                  multi_polygon_nodes=int((nodes[:,2]>1).sum()),
                  separation_deg=float(np.degrees(np.arccos(v@light))))
    done.write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    for task in sys.argv[1:]:
        if task=='build':
            build(work,'LSV_JOINT_BVH','ArcadeBake.exe',extra_defines=('LSV_ARCADE_JOINT=1',))
        else:
            run(int(task))
