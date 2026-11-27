@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist "%~dp0.venv\Scripts\python.exe" set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PY_EXE if exist "%~dp0python\python.exe" set "PY_EXE=%~dp0python\python.exe"

if not defined PY_EXE (
    where py >nul 2>&1
    if not errorlevel 1 (
        echo [初回セットアップ] .venv を作成し依存パッケージをインストールします...
        py -3 -m venv "%~dp0.venv"
        if not errorlevel 1 set "PY_EXE=%~dp0.venv\Scripts\python.exe"
    )
)
if not defined PY_EXE (
    where python >nul 2>&1
    if not errorlevel 1 (
        echo [初回セットアップ] .venv を作成し依存パッケージをインストールします...
        python -m venv "%~dp0.venv"
        if not errorlevel 1 set "PY_EXE=%~dp0.venv\Scripts\python.exe"
    )
)
if not defined PY_EXE (
    echo [ERROR] Python 3.11 以上が見つかりません。
    echo         https://www.python.org/downloads/ から Python 3.11 / 3.12 をインストールしてください。
    if "%~1"=="" pause
    exit /b 1
)

"%PY_EXE%" -c "import jinja2, regex, PIL, psutil, huggingface_hub" >nul 2>&1
if not errorlevel 1 goto :deps_ok

if /i not "%PY_EXE%"=="%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] Python 環境に必要なパッケージが不足しています。".venv" を削除して再実行するか pip install -r requirements.txt を実行してください。
    if "%~1"=="" pause
    exit /b 1
)

echo [依存パッケージ導入] requirements.txt をインストールしています...
"%PY_EXE%" -m pip install --upgrade pip
set "SEIDAN_RC=%ERRORLEVEL%"
if not "%SEIDAN_RC%"=="0" exit /b %SEIDAN_RC%
"%PY_EXE%" -m pip install -r "%~dp0requirements.txt"
set "SEIDAN_RC=%ERRORLEVEL%"
if not "%SEIDAN_RC%"=="0" exit /b %SEIDAN_RC%

:deps_ok
"%PY_EXE%" -X utf8 "%~dp0scripts\download_model.py" %*
set "SEIDAN_RC=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %SEIDAN_RC%
