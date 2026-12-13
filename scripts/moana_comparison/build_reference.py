"""Link an isolated CPU PBRT executable against the baker's loader and Embree 3."""
import re
import subprocess
from pathlib import Path

scripts=Path(__file__).resolve().parent
repo=scripts.parents[1]
source=repo/'build/isMountainA-pbrt-reference-src/src/pbrt/cpu'
build=repo/'build/isMountainA-pbrt-reference-build'
work=repo/'build/moana-frame90'
work.mkdir(exist_ok=True)
embree=Path('E:/syc/dyagn/build/vcpkg_installed/x64-windows')
lsv=repo/'LargeSceneVoxelization'
deps=lsv/'build/_deps'
# Reuse the original PBRT primitive dispatch for every other primitive.
src=(source/'primitive.cpp').read_text(encoding='utf8')
for key,body in [('Bounds3f Primitive::Bounds() const {','bounds()'),
                 (' Primitive::Intersect(const Ray &r, Float tMax) const {','hit(r,tMax)'),
                 (' Primitive::IntersectP(const Ray &r, Float tMax) const {','blocked(r,tMax)')]:
    assert src.count(key)==1
    src=src.replace(key,key+'\n    if (ptr()==moana::marker) return moana::'+body+';')
render=(source/'render.cpp').read_text(encoding='utf8')
render,count=re.subn(r'Primitive accel = parsedScene\.CreateAggregate\([^;]+;', 'Primitive accel = moana::load();',render)
assert count==1
(work/'adapter.cpp').write_text('#include "moana_accel.cpp"\n'+src+'\n'+render,encoding='utf8')
# Match the macros, dependencies and ABI of the existing local PBRT Release build.
tlog=build/'pbrt_exe.dir/Release/pbrt_exe.tlog'
def flags(name):
    return (tlog/(name+'.command.1.tlog')).read_text(encoding='utf-16').splitlines()[1]
cl=flags('CL').split(' /Fo')[0]+' /wd4244 /wd4305 /wd4267 /wd4838'
# PBRT's aggregates depend on C++17 initialization rules. Stage the loader's
# declarations with the equivalent MSVC intrinsic for its C++20 popcount helper.
for header in ('Types.h','Triangle.h','AABB.h','SceneLoader.h','PbrtSceneLoader.h'):
    code=(lsv/header).read_text(encoding='utf8')
    (work/header).write_text(code.replace('std::popcount(', '__popcnt('), encoding='utf8')
includes=[scripts,work,lsv,deps/'glm-src',deps/'stb-src',deps/'assimp-src/include',deps/'assimp-build/include',repo/'external/fmt/include',embree/'include']
cl+=' '+' '.join('/I"'+str(d)+'"' for d in includes)
cl+=f' /arch:AVX2 /bigobj /Fo"{work}/adapter.obj" "{work}/adapter.cpp"'
link=flags('link')
libs=link[link.index('RELEASE\\LIBPBRT.LIB'):link.index('/MANIFEST')].strip()
link=f'/nologo /INCREMENTAL:NO /OUT:"{work}/moana-pbrt.exe" "{work}/adapter.obj" pbrt_exe.dir/Release/pbrt.obj {libs} "{embree}/lib/embree3.lib" "{lsv}/build/Release/VoxelizationCore.lib" "{deps}/assimp-build/lib/Release/assimp-vc143-mt.lib"'
(work/'cl.rsp').write_text(cl)
(work/'link.rsp').write_text(link)
cmd=work/'build.cmd'
cmd.write_text(f'''@echo off
call "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\Common7\\Tools\\VsDevCmd.bat" -arch=x64 -no_logo
if errorlevel 1 exit /b 1
cl @"{work}/cl.rsp"
if errorlevel 1 exit /b 1
link @"{work}/link.rsp"
exit /b %errorlevel%
''')
subprocess.run([str(cmd)],cwd=build,check=True)
