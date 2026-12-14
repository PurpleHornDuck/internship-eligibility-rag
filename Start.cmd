@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install

echo Creating a local Python environment for Noticewise...
py -3.12 -V >nul 2>&1
if errorlevel 1 goto try_python
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto install

:try_python
python -c "import sys,struct; assert (3,11) <= sys.version_info[:2] <= (3,13) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto need_python
python -m venv .venv
if errorlevel 1 goto failed

:install
if /I "%~1"=="neural" goto neural
"%PY%" -c "import rag, uvicorn, fastapi, python_multipart" >nul 2>&1
if not errorlevel 1 goto launch
echo Installing the baseline packages. Internet access is needed for setup.
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
goto launch

:neural
echo Installing neural mode. PyTorch can take several minutes to download.
"%PY%" -m pip install --disable-pip-version-check -r requirements-neural.txt
if errorlevel 1 goto failed
echo Select Neural RAG in the browser. The first search downloads both models.

:launch
echo Opening http://127.0.0.1:8000 in your browser. Press Ctrl+C here to stop.
"%PY%" app.py --open
if errorlevel 1 goto failed
exit /b 0

:need_python
echo Install 64-bit Python 3.12 from python.org, enable Add Python to PATH, then try again.
pause
exit /b 1

:failed
echo Setup or startup failed. Check the message above and the README.
pause
exit /b 1
