@rem Skyrim VR build (preset release-vr, GF_VR). Same steps as build.cmd; output build\release-vr\GroundFog.dll.
@echo off
setlocal EnableDelayedExpansion
if exist "D:\DEV\GroundFog-wt\GAME_RUNNING" (
    echo ERROR: a game measurement is running ^(D:\DEV\GroundFog-wt\GAME_RUNNING exists^); no build until it is removed.
    exit /b 3
)

set "ROOT=%~dp0"
set "BUILD=%ROOT%build\release-vr"

set "VCVARS="
rem Visual Studio 18 (this PC) first, then 2022.
for %%V in (18 2022) do (
    for %%E in (BuildTools Community Professional Enterprise) do (
        for %%P in ("%ProgramFiles%" "%ProgramFiles(x86)%") do (
            if not defined VCVARS (
                if exist "%%~P\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                    set "VCVARS=%%~P\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat"
                )
            )
        )
    )
)

if not defined VCVARS (
    echo ERROR: no Visual Studio 18 or 2022 vcvars64.bat found.
    exit /b 1
)

if not defined VCPKG_ROOT set "VCPKG_ROOT=C:\Dev\vcpkg"

call "%VCVARS%" >nul
if errorlevel 1 (
    echo ERROR: vcvars64 failed.
    exit /b 1
)

cd /d "%ROOT%"

if not exist "%BUILD%\CMakeCache.txt" (
    cmake --preset release-vr || exit /b 1
)

cmake --build "%BUILD%" || exit /b 1

rem the shipped shader files (kept where they are still right, so only changed shaders are compiled again)
if not exist "%BUILD%\ShaderPack.exe" (
    echo ERROR: "%BUILD%\ShaderPack.exe" was not built, so the shipped shaders were not made. Check the cmake build output above.
    goto :fail
)
"%BUILD%\ShaderPack.exe" "%ROOT%dist\SKSE\Plugins\GroundFogShaders" > "%BUILD%\shader-pack.log" 2>&1
if !errorlevel! neq 0 (
    echo ERROR: the shipped shaders could not be made:
    type "%BUILD%\shader-pack.log"
    goto :fail
)
type "%BUILD%\shader-pack.log"

if not exist "%BUILD%\FogShaderCheck.exe" (
    echo ERROR: "%BUILD%\FogShaderCheck.exe" was not built, so the offline shader check did not run. Check the cmake build output above.
    goto :fail
)
"%BUILD%\FogShaderCheck.exe" > "%BUILD%\shader-check.log" 2>&1
if !errorlevel! neq 0 (
    echo ERROR: the offline shader check failed:
    type "%BUILD%\shader-check.log"
    goto :fail
)
type "%BUILD%\shader-check.log"

echo Done.
endlocal
exit /b 0

:fail
exit /b 1
