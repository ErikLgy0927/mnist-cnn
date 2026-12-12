@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    if exist ".venv" (
        echo Existing .venv is not usable. Rename it before retrying.
        goto failed
    )
    py -3.12 -c "import struct, tkinter; assert struct.calcsize('P') == 8" >nul 2>&1
    if errorlevel 1 (
        echo Install 64-bit Python 3.12 with the Python Launcher and Tcl/Tk, then retry.
        goto failed
    )
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" -c "import sys, struct, tkinter; assert sys.version_info[:2] == (3, 12); assert struct.calcsize('P') == 8"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip --disable-pip-version-check install torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import torch, torchvision, numpy, PIL, sklearn, matplotlib, nbformat, nbclient, nbconvert, ipykernel, jupyterlab, ipywidgets, tkinter; assert torch.__version__ == '2.5.1+cpu'; assert torchvision.__version__ == '0.20.1+cpu'; print('All imports passed.')"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m ipykernel install --sys-prefix --name python3 --display-name "MNIST CNN (Project Python 3.12 CPU)"
if errorlevel 1 goto failed
echo Setup complete. In VS Code select .venv\Scripts\python.exe.
echo Open the recognition launcher or the notebook launcher.
popd
if /i not "%~1"=="/nopause" pause
exit /b 0

:failed
echo Setup did not finish. Check the message above before retrying.
popd
if /i not "%~1"=="/nopause" pause
exit /b 1
