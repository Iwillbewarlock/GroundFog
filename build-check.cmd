@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "VCPKG_ROOT=C:\Dev\vcpkg"
cd /d "%~dp0"
cmake --build build\release --target FogShaderCheck ShaderPack || exit /b 1
rem the shipped shader files first: the check compares them with the current sources
build\release\ShaderPack.exe "%~dp0dist\SKSE\Plugins\GroundFogShaders" || exit /b 1
build\release\FogShaderCheck.exe
