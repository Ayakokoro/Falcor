@echo off
setlocal
cd /d "%~dp0..\..\.." || exit /b 1
if not defined VSCMD_VER call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "OUT=build\moana-mountainb-bake"
set "LSV=LargeSceneVoxelization"
set "DEPS=%LSV%\build\_deps"
if not exist "%OUT%" mkdir "%OUT%"
for %%b in (split occupancy) do (
    cl.exe /nologo /std:c++20 /O2 /Ob2 /GL /MD /EHsc /DNDEBUG /DFMT_SHARED /DLSV_HAS_SLANG=1 /arch:AVX2 /fp:fast ^
        /I %LSV% /I %DEPS%\glm-src /I %DEPS%\stb-src /I external\fmt\include /I external\packman\slang\include ^
        /I %DEPS%\assimp-src\include /I %DEPS%\assimp-build\include ^
        /Fo%OUT%\%%b.obj /Fe%OUT%\%%b.exe scripts\moana_comparison\mountain_b\%%b.cpp ^
        %LSV%\build\Release\VoxelizationCore.lib %DEPS%\fmt-build\Release\fmt.lib ^
        %DEPS%\assimp-build\lib\Release\assimp-vc143-mt.lib %DEPS%\assimp-build\contrib\zlib\Release\zlibstatic.lib ^
        /link /LTCG
    if errorlevel 1 exit /b 1
)
