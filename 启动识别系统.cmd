@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Project environment not found. Run setup_cpu.cmd first.
    goto failed
)
if not exist "app.py" (
    echo app.py is missing. Extract the complete project first.
    goto failed
)
if not exist "predict.py" (
    echo predict.py is missing. Extract the complete project first.
    goto failed
)
if not exist "outputs\digit_cnn_inference.pt" (
    echo Model missing: outputs\digit_cnn_inference.pt
    echo Extract the complete project, or run train.py to generate the model.
    goto failed
)
if not exist ".run" mkdir ".run"
if not exist ".run" goto failed
echo Starting recognition. Keep this launcher open while using the app.
".venv\Scripts\python.exe" "app.py" >".run\desktop.log" 2>&1
if errorlevel 1 (
    echo Recognition exited with an error. Log:
    type ".run\desktop.log"
    goto failed
)
popd
exit /b 0

:failed
echo See README.md and the reproduction guide for setup instructions.
popd
if /i not "%~1"=="/nopause" pause
exit /b 1
