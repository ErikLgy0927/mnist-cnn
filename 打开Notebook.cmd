@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Project environment not found. Run setup_cpu.cmd first.
    goto failed
)
if not exist "MNIST_CNN.ipynb" (
    echo MNIST_CNN.ipynb is missing. Extract the complete project first.
    goto failed
)
echo Opening MNIST_CNN.ipynb in JupyterLab.
echo Keep this window open while working in the notebook.
".venv\Scripts\python.exe" -m jupyterlab --ip=127.0.0.1 --port=8890 --ServerApp.port_retries=20 --LabApp.default_url=/lab/tree/MNIST_CNN.ipynb
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Notebook did not start. Read the error above; run setup_cpu.cmd if dependencies are missing.
popd
if /i not "%~1"=="/nopause" pause
exit /b 1
