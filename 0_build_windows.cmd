@echo off
setlocal EnableExtensions EnableDelayedExpansion
rem Build multi-arch seidan-serve.exe AND static CPU seidan-vision.exe on Windows
rem (Visual Studio 2022 + CUDA 12.8-12.9 + Ninja + CMake 3.24+)
rem
rem Optional environment overrides:
rem   SEIDAN_GGML_DIR         Optional path to local llama.cpp checkout for seidan-serve
rem   SEIDAN_VISION_LLAMA_DIR Optional path to local llama.cpp checkout (GLM5V) for seidan-vision
rem   CUDA_ARCHS              Semicolon-separated CUDA architectures (default: 70;75;80;86;89;120)
rem   BUILD_DIR               CMake build directory (default: build)
rem   BUILD_JOBS              Parallel build jobs (default: auto)

if not defined SEIDAN_GGML_DIR if defined SPARSION_GGML_DIR set "SEIDAN_GGML_DIR=%SPARSION_GGML_DIR%"
set "GGML_ARG="
if defined SEIDAN_GGML_DIR set GGML_ARG="-DSTRATA_GGML_DIR=%SEIDAN_GGML_DIR%"
set "VISION_LLAMA_ARG="
if defined SEIDAN_VISION_LLAMA_DIR set VISION_LLAMA_ARG="-DSEIDAN_VISION_LLAMA_DIR=%SEIDAN_VISION_LLAMA_DIR%"

if not defined CUDA_ARCHS set "CUDA_ARCHS=70;75;80;86;89;120"
if not defined BUILD_DIR set "BUILD_DIR=%~dp0build"

if defined VCINSTALLDIR goto :vs_ready

set "VS_VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :vs_fallback
set "VS_VER=[17.0,18.0)"
set "VS_INSTALL="
for /f "usebackq tokens=*" %%I in (`""!VSWHERE!" -latest -products * -version !VS_VER! -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath"`) do set "VS_INSTALL=%%I"
if defined VS_INSTALL if exist "%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat" set "VS_VCVARS=%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat"

:vs_fallback
if defined VS_VCVARS goto :vs_call
for %%E in (Community Professional Enterprise BuildTools) do (
    if not defined VS_VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        set "VS_VCVARS=C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VS_VCVARS (
    echo [ERROR] Visual Studio 2022 vcvars64.bat not found. Run from a VS 2022 x64 Developer Command Prompt.
    exit /b 1
)

:vs_call
call "%VS_VCVARS%"
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

:vs_ready

echo ========================================================================
echo  [1/2] Building seidan-serve.exe (CUDA archs: %CUDA_ARCHS%)
echo ========================================================================
cmake -S "%~dp0." -B "%BUILD_DIR%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_GLM_V100_TIER=ON ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_PORTABLE=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  %GGML_ARG% ^
  -DCMAKE_CUDA_ARCHITECTURES="%CUDA_ARCHS%"
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

if defined BUILD_JOBS (
    cmake --build "%BUILD_DIR%" --target seidan-serve --parallel %BUILD_JOBS%
) else (
    cmake --build "%BUILD_DIR%" --target seidan-serve --parallel
)
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

echo ========================================================================
echo  [2/2] Building standalone static seidan-vision.exe (CPU / zero DLLs)
echo ========================================================================
cmake -S "%~dp0tools\vision" -B "%BUILD_DIR%\vision" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSEIDAN_VISION_PORTABLE=ON ^
  %VISION_LLAMA_ARG%
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

if defined BUILD_JOBS (
    cmake --build "%BUILD_DIR%\vision" --target seidan-vision --parallel %BUILD_JOBS%
) else (
    cmake --build "%BUILD_DIR%\vision" --target seidan-vision --parallel
)
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

if not exist "%~dp0vision" mkdir "%~dp0vision"
copy /y "%BUILD_DIR%\vision\seidan-vision.exe" "%~dp0vision\seidan-vision.exe" >nul
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

echo.
echo [OK] Build complete:
echo      - %BUILD_DIR%\seidan-serve.exe
echo      - %~dp0vision\seidan-vision.exe
exit /b 0
