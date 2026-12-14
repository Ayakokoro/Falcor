"""Link an isolated CPU PBRT executable against the baker's loader and Embree 3."""
import re
import subprocess
import sys
from pathlib import Path

scripts=Path(__file__).resolve().parent
repo=scripts.parents[1]
source=repo/'build/isMountainA-pbrt-reference-src/src/pbrt/cpu'
build=repo/'build/isMountainA-pbrt-reference-build'
batch = '--batch' in sys.argv
coast = batch or '--coast' in sys.argv
work=repo/('build/moana-batch-pbrt' if batch else 'build/moana-coast-pbrt' if coast else 'build/moana-frame90')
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
compile_extra = ''
extra_obj = ''
main_obj = 'pbrt_exe.dir/Release/pbrt.obj'
if batch:
    # All camera headers share one world-space MOANA_ENTRIES aggregate. Keep
    # the regular executable's multi-file parsing unchanged for other uses.
    cmd_source = (source.parent/'cmd/pbrt.cpp').read_text(encoding='utf8')
    start = cmd_source.index('BasicScene scene;')
    end = cmd_source.index('CleanupPBRT();',start)
    block = cmd_source[start:end]
    assert block.count('ParseFiles(&builder, filenames);') == 1
    block = block.replace('ParseFiles(&builder, filenames);',
                          'ParseFiles(&builder, pstd::span<const std::string>(&header, 1));')
    loop = 'for (const auto &header : filenames) {\n' + block + '\n}\n'
    (work/'batch.cpp').write_text(cmd_source[:start]+loop+cmd_source[end:],encoding='utf8')
    main_obj = f'"{work}/batch.obj"'
    (work/'batch.rsp').write_text(cl+f' /bigobj /Fo{main_obj} "{work}/batch.cpp"')
    compile_extra += f'cl @"{work}/batch.rsp"\nif errorlevel 1 exit /b 1\n'
    cl += ' /DMOANA_BATCH=1'
if coast:
    # Isolate the direct-light comparison in a separate copy of PathIntegrator.
    # The input has one environment, optional invisible lights, ideal water and diffuse meshes.
    # Keep both MIS strategies after the diffuse hit, skipping water for both.
    code=(source/'integrators.cpp').read_text(encoding='utf8')
    start=code.index('SampledSpectrum PathIntegrator::Li(')
    end=code.index('SampledSpectrum PathIntegrator::SampleLd(',start)
    body=code[start:end]
    intersect='pstd::optional<ShapeIntersection> si = Intersect(ray);'
    stop='if (depth++ == maxDepth)\n            break;'
    assert body.count(intersect)==1 and body.count(stop)==1
    body=body.replace(intersect, '''pstd::optional<ShapeIntersection> si;
        if (anyNonSpecularBounces) {
            if (IntersectP(ray)) break;
        } else {
            si = Intersect(ray);
        }''')
    body=body.replace(stop, '''if (IsNonSpecular(bsdf.Flags()) ? maxDepth < 1 : depth >= 8) break;
        ++depth;''')
    (work/'integrators.cpp').write_text(code[:start]+body+code[end:],encoding='utf8')
    (work/'path.rsp').write_text(cl+f' /bigobj /Fo"{work}/integrators.obj" "{work}/integrators.cpp"')
    compile_extra+=f'cl @"{work}/path.rsp"\nif errorlevel 1 exit /b 1\n'
    extra_obj=f'"{work}/integrators.obj" '
    cl+=' /DMOANA_COAST=1'
cl+=f' /arch:AVX2 /bigobj /Fo"{work}/adapter.obj" "{work}/adapter.cpp"'
link=flags('link')
libs=link[link.index('RELEASE\\LIBPBRT.LIB'):link.index('/MANIFEST')].strip()
link=f'/nologo /INCREMENTAL:NO /OUT:"{work}/moana-pbrt.exe" "{work}/adapter.obj" {extra_obj}{main_obj} {libs} "{embree}/lib/embree3.lib" "{lsv}/build/Release/VoxelizationCore.lib" "{deps}/assimp-build/lib/Release/assimp-vc143-mt.lib"'
(work/'cl.rsp').write_text(cl)
(work/'link.rsp').write_text(link)
cmd=work/'build.cmd'
cmd.write_text(f'''@echo off
call "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\Common7\\Tools\\VsDevCmd.bat" -arch=x64 -no_logo
if errorlevel 1 exit /b 1
cl @"{work}/cl.rsp"
if errorlevel 1 exit /b 1
{compile_extra}link @"{work}/link.rsp"
exit /b %errorlevel%
''')
subprocess.run([str(cmd)],cwd=build,check=True)
