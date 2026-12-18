"""Render each mask variant with identical geometry, camera, seeds and lights."""
from pathlib import Path
import sys,os,hashlib,json,ctypes,subprocess
from mask_pack import pack,repo,here,study
ctypes.windll.kernel32.SetErrorMode(0x8003)
runtime=repo/'build/moana-mask-bvh/runtime'
projection='--projection' in sys.argv
if projection:study=repo/'captures/moana-mask-projection'
for case in (s for s in sys.argv[1:] if s!='--projection'):
    job=study/case
    if not (job/'bake/verified.json').exists():raise ValueError('Incomplete bake '+case)
    pack(case,study,projection=projection)
    receipt=json.loads((job/'variants/receipt.json').read_text())
    dest=job/'render'
    dest.mkdir(exist_ok=True)
    size=(64,64) if case in ['greasewood','cypress'] else (1280,540)
    for ground in (['normal','black'] if case=='moana' else ['normal']):
        status=dest/(ground+'-status.txt')
        status.write_text('running')
        env=dict(os.environ,MASK_CASE=case,MASK_VARIANTS=str(job/'variants'),MASK_GROUND=ground,FALCOR_DEVMODE='0')
        args=[str(runtime/'Mogwai.exe'),'--headless','--width',str(size[0]),'--height',str(size[1]),
              '--script',str(here/'mask_capture.py'),'--logfile',str(dest/(ground+'-mogwai.log'))]
        log=dest/(ground+'-stdout.log')
        with log.open('wb') as f:
            p=subprocess.run(args,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        if p.returncode or status.read_text()!='ok':raise RuntimeError(case,p.returncode,status.read_text(),log)
        text=log.read_text(errors='replace')
        expected=4 if case=='original' else 1 if case=='moana' else 3
        for mode in ['paired','bvh']:
            assert text.count('Study loaded '+mode+' '+str(receipt['payloads'])+' mask records')==expected
        assert text.count('Study loaded mask ')==expected-1
        print(case,ground,'OK',flush=True)
