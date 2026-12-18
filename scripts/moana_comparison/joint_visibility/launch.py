import os,subprocess,sys,json,ctypes
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
repo=here.parents[2]
base=repo/'captures/moana-shrub-512'
study=repo/'captures/moana-joint'
runtime=repo/'build/moana-joint/runtime'
smoke='--smoke' in sys.argv
out=study/('smoke' if smoke else 'timed' if '--timed' in sys.argv else 'repeats' if '--repeat' in sys.argv else 'render')
fits=out if smoke else study/'fit'
out.mkdir(exist_ok=True)
manifest=json.loads((base/'cluster-normal.json').read_text())
if smoke:
    L=9008
    tmp=np.zeros(32+L*69,'<f4')
    tmp[:12]=np.fromfile(study/'lights.f32','<f4')
    tmp[12]=L
    tmp[32:32+L].view('<u4')[:]=128
    tmp[32+2*L:]=.5
    tmp.tofile(fits/'gpu.bin')
    np.zeros((32,32,32,4),'<f2').tofile(fits/'lut.f16')
else:
    receipt=json.loads((fits/'stats.json').read_text())
    grid=Path(receipt['grid'])
    import hashlib
    for suffix,h in receipt['hashes'].items():
        assert hashlib.sha256(Path(str(grid)+suffix).read_bytes()).hexdigest()==h
    manifest['prototypes'][0]['file']=grid.as_posix()
(out/'scene.json').write_text(json.dumps(manifest,indent=2))
env=dict(os.environ,FALCOR_DEVMODE='0',JOINT_OUT=str(out),JOINT_FIT=str(fits),
    JOINT_ROUNDS='5' if '--repeat' in sys.argv or '--timed' in sys.argv else '1',
    JOINT_LIGHTS=os.getenv('JOINT_LIGHTS','normal,front,side,back'),
    JOINT_MODES=os.getenv('JOINT_MODES','off,ratio,raw,exp,shared,mask'),JOINT_SPP='8' if smoke else '512')
ctypes.windll.kernel32.SetErrorMode(0x8003)
args=[str(runtime/'Mogwai.exe'),'--headless','--width','1280','--height','540','--script',str(here/'render.py'),'--logfile',str(out/'mogwai.log')]
(out/'status.txt').write_text('running')
with (out/'stdout.log').open('wb') as log:
    p=subprocess.run(args,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
status=(out/'status.txt').read_text()
print(p.returncode,status)
if status!='ok' or p.returncode:raise SystemExit(1)
