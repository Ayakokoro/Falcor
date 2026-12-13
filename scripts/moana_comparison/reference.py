"""Render frame 90 or the M1 forest coast using PBRT-v4 and the baker's input meshes."""
from pathlib import Path
import sys,os,json,ctypes,subprocess,time,re,math
import numpy as np
base=Path(__file__).resolve().parents[2]
coast='--coast' in sys.argv
work=base/('build/moana-coast-pbrt' if coast else 'build/moana-frame90')
bakes=Path(os.getenv('MOANA_GRIDS','C:/Users/user/MoanaVoxelBakes'))
out=bakes/'comparison'/('M1-wide-1024spp' if coast else 'frame90-1024spp')
camera=out/('m1.pbrt' if coast else 'frame90.pbrt')
resolution=(1280,540) if coast else (1920,804)
assets=Path(os.getenv('MOANA_PBRT','E:/syc/island/island/pbrt-v4'))
previous=base/'captures/isMountainA-pbrt/terrain-r1024-s1024-cloudy-sunset'
sky=previous/'cloudy-sunset_4K-equalarea.exr'
binary=work/'moana-pbrt.exe'
native=base/'build/isMountainA-pbrt-reference-build/Release/pbrt.exe'
dlls=[Path('E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin'),base/'LargeSceneVoxelization/build/Release']
env=dict(os.environ,MOANA_PBRT=str(assets),PATH=os.pathsep.join(map(str,dlls))+os.pathsep+os.environ['PATH'])
def pfm(file):
    with file.open('rb') as f:
        assert f.readline().strip()==b'PF'
        w,h=map(int,f.readline().split())
        scale=float(f.readline())
        a=np.fromfile(f,dtype='<f4' if scale<0 else '>f4').reshape(h,w,3)[::-1]*abs(scale)
    assert np.isfinite(a).all()
    return a
def fixture():
    # Compare identical 128x128 rays against unmodified PBRT on the prior MountainA scene.
    original=(previous/'reference.pbrt').read_text(encoding='utf8')
    original=original.replace('cloudy-sunset_4K-equalarea.exr',sky.as_posix()).replace('[ 512 ]','[ 128 ]',2)
    (work/'test.pbrt').write_text(original,encoding='utf8')
    (work/'test-header.pbrt').write_text(original.split('MakeNamedMaterial')[0],encoding='utf8')
    (work/'test-list.txt').write_text(str(bakes/'grids/isMountainA/source.pbrt')+'\n')
    env['MOANA_ENTRIES']=str(work/'test-list.txt')
    for exe,src,result in [(binary,'test-header.pbrt','embedded'),(native,'test.pbrt','native')]:
        subprocess.run([exe,'--render-coord-sys','world','--spp','8','--outfile',result+'.pfm',src],env=env,cwd=work,check=True)
    a=pfm(work/'native.pfm')
    b=pfm(work/'embedded.pfm')
    print('stock vs accelerated',a.shape,a.mean(),b.mean(),'mae',np.abs(a-b).mean(),'max',np.abs(a-b).max(),flush=True)
    assert np.abs(a-b).mean()<0.001
def headroom():
    buf=ctypes.create_string_buffer(64)
    ctypes.c_uint32.from_buffer(buf).value=len(buf)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(buf)
    return ctypes.c_uint64.from_buffer(buf,32).value/2**30
def report(start, **data):
    progress=out/'pbrt-status.json'
    tmp=progress.with_suffix('.tmp')
    for attempt in range(15):
        try:
            tmp.write_text(json.dumps(dict(seconds=round(time.monotonic()-start,1),**data),indent=2))
            tmp.replace(progress)
            return
        except PermissionError:
            if attempt==14:
                if data['phase']=='active':
                    return
                raise
            time.sleep(0.1)

def finish(start, code):
    if code:
        report(start,phase='error',code=code)
        raise RuntimeError('PBRT error, check pbrt.log')
    result=out/'pbrt-progress.pfm'
    a=pfm(result)
    assert a.shape==(*resolution[::-1],3) and np.ptp(a)>0.05
    log=(out/'pbrt.log').read_text(errors='replace')
    assert log.count('Cumulative prototypes')==20 and 'Rendering:' in log
    if coast:
        assert log.count('PBRT water dielectric eta=1.1')==1
    result.replace(out/'pbrt-reference.pfm')
    report(start,phase='complete',spp=1024,mean=float(a.mean()))
    print((out/'pbrt-status.json').read_text(),flush=True)

def watch_running():
    """Reattach after an interrupted monitor, without restarting the CPU render."""
    from ctypes import wintypes as w
    lib=ctypes.WinDLL('kernel32',use_last_error=True)
    lib.OpenProcess.argtypes=(w.DWORD,w.BOOL,w.DWORD)
    lib.OpenProcess.restype=w.HANDLE
    lib.QueryFullProcessImageNameW.argtypes=(w.HANDLE,w.DWORD,w.LPWSTR,ctypes.POINTER(w.DWORD))
    lib.GetExitCodeProcess.argtypes=(w.HANDLE,ctypes.POINTER(w.DWORD))
    lib.WaitForSingleObject.argtypes=(w.HANDLE,w.DWORD)
    lib.CloseHandle.argtypes=(w.HANDLE,)
    status=json.loads((out/'pbrt-status.json').read_text())
    assert status['phase']=='active'
    pid=status['pid']
    handle=lib.OpenProcess(0x00101000,False,pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        filename=ctypes.create_unicode_buffer(1024)
        size=w.DWORD(len(filename))
        if not lib.QueryFullProcessImageNameW(handle,0,filename,ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        assert Path(filename.value).samefile(binary)
        start=time.monotonic()-(time.time()-camera.stat().st_mtime)
        print('Monitoring',pid,filename.value,flush=True)
        while True:
            state=lib.WaitForSingleObject(handle,5000)
            if state==0:
                break
            if state!=258:
                raise ctypes.WinError(ctypes.get_last_error())
            report(start,phase='active',pid=pid,free=round(headroom(),2))
        code=w.DWORD()
        if not lib.GetExitCodeProcess(handle,ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        finish(start,code.value)
    finally:
        lib.CloseHandle(handle)

def coast_header():
    # forest.pyscene's wide M1, 24 mm high film, horizontal PBRT screen window ±1.
    w,h=resolution
    aspect=w/h
    fov=math.degrees(2*math.atan(24*aspect/(2*2100)))
    return f'''# M1 - Forest coast 1 to 1
Scale -1 1 1
Film "rgb"
    "integer xresolution" [ {w} ]
    "integer yresolution" [ {h} ]
LookAt -230611.752 302696.22 207282.57
       2020 400 -2180
       0 1 0
Camera "perspective"
    "float fov" [ {fov} ]
    "float screenwindow" [ -1 1 {-1/aspect} {1/aspect} ]
    "float frameaspectratio" [ {aspect} ]
    "float lensradius" [ 0 ]
'''

def run():
    out.mkdir(parents=True,exist_ok=True)
    status=json.loads((bakes/'status.json').read_text())
    assert status['completed']==status['total']==20
    parts=list(status['components'])
    # Build large unique meshes before the many small groundcover placements.
    first=['isIronwoodA1','isIronwoodB','isPalmRig','isPandanusA','isCoral','osOcean','isMountainB']
    last=['isDunesB','isBeach']
    order=first+[x for x in parts if x not in first+last]+last
    assert sorted(parts)==sorted(order)
    entry=out/'pbrt-entries.txt'
    entry.write_text(''.join(str((bakes/'grids'/x/'source.pbrt').resolve(strict=True))+'\n' for x in order))
    env['MOANA_ENTRIES']=str(entry)
    if coast:
        header=coast_header()
    else:
        source=(assets/'island.pbrt').read_text(encoding='utf8')
        header=source.split('# shotCam')[0]
    assert 'LookAt' in header and 'screenwindow' in header
    header=re.sub(r'\s*"float maxcomponentvalue"\s*\[\s*10\s*\]', '',header)
    camera.write_text(header+f'''
PixelFilter "box"
Sampler "zsobol" "integer pixelsamples" [ 1024 ]
Integrator "path" "integer maxdepth" [ 1 ]
WorldBegin
AttributeBegin
    Rotate -90 1 0 0
    LightSource "infinite" "string filename" [ "{sky.resolve(strict=True).as_posix()}" ]
AttributeEnd
# Geometry is supplied to the CPU aggregate by pbrt-entries.txt
''',encoding='utf8')
    args=[binary,'--render-coord-sys','world','--nthreads','30','--spp','1024','--write-partial-images','--outfile',out/'pbrt-progress.pfm',camera]
    start=time.monotonic()
    print('Rendering',camera,'system commit free',round(headroom(),1),'GiB',flush=True)
    with (out/'pbrt.log').open('wb') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,cwd=out,env=env)
        while proc.poll() is None:
            h=headroom()
            if h<3.0:
                proc.terminate()
                proc.wait()
                report(start,phase='memory guard',free=round(h,2))
                raise RuntimeError('Less than 3 GiB remaining commit')
            report(start,phase='active',pid=proc.pid,free=round(h,2))
            time.sleep(2)
    finish(start,proc.returncode)
if __name__=='__main__':
    if '--test' in sys.argv:fixture()
    elif '--watch-running' in sys.argv:watch_running()
    else:run()
