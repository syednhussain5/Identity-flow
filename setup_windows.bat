@echo off
REM One-time setup on Windows (Python 3.9-3.12). For an NVIDIA GPU, install the CUDA build of
REM PyTorch first (see README) and swap onnxruntime for onnxruntime-gpu.
python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
python tools\download_models.py || goto :error
echo.
echo Done. Start with:  .venv\Scripts\activate ^&^& python run.py --source samples\sample.mp4
goto :eof
:error
echo Setup failed with error %errorlevel%.
exit /b %errorlevel%
