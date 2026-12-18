"""Run comparison in the separate transfer runtime, one scene at a time."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,ctypes
import numpy as np
here=Path(__file__).resolve().parent
repo=here.parents[2]
runtime=repo/'build/moana-transfer/runtime'
ctypes.windll.kernel32.SetErrorMode(0x8003)
for requested in sys.argv[1:]:
    ground='black' if requested=='moana-black' else 'normal'
    case='moana' if requested=='moana-black' else requested
    assert case in ('greasewood','cypress','moana')
    job=repo/'captures/moana-transfer'/case
    dest=job/'render'
    dest.mkdir(exist_ok=True)
    fit=job/'fit'
    receipt=json.loads((fit/'stats.json').read_text())
    assert (fit/'lut.f16').read_bytes()==(repo/'captures/moana-joint/fit/lut.f16').read_bytes()
    for s,h in receipt['hashes'].items():
        assert hashlib.sha256((job/'bake'/('cluster.bin'+s)).read_bytes()).hexdigest()==h
    size=(1280,540) if case=='moana' else (64,64)
    prefix='black-' if ground=='black' else ''
    args=[str(runtime/'Mogwai.exe'),'--headless','--width',str(size[0]),'--height',str(size[1]),
          '--script',str(here/'transfer_capture.py'),'--logfile',str(dest/(prefix+'mogwai.log'))]
    (dest/'status.txt').write_text('running')
    env=dict(os.environ,JOINT_FIT=str(fit),JOINT_CASE=case,FALCOR_DEVMODE='0',TRANSFER_GROUND=ground)
    with (dest/(prefix+'stdout.log')).open('wb') as log:
        p=subprocess.run(args,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    status=(dest/'status.txt').read_text()
    if status!='ok' or p.returncode:raise RuntimeError(case,p.returncode,status)
    for tag in ((ground,) if case=='moana' else ('project','side','back')):
        off=np.load(dest/(tag+'-off.npy'))
        for mode in ('ratio','mask','raw','exp','shared'):
            diff=off-np.load(dest/(tag+'-'+mode+'.npy'))
            assert diff.min()>=-2.e-6 and diff.max()>1.e-6,(case,tag,mode,diff.min(),diff.max())
    print(case,status)
