@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\pip.exe" (
    echo Virtual environment not found. Run setup first:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -e .
    exit /b 1
)

echo Installing CUDA-enabled PyTorch (cu124) and project dependencies...
echo Removing any existing CPU-only torch build first...
echo.

".venv\Scripts\pip.exe" uninstall -y torch torchvision torchaudio >nul 2>&1

".venv\Scripts\pip.exe" install torch --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 exit /b 1

".venv\Scripts\pip.exe" install -e .
if errorlevel 1 exit /b 1

echo.
".venv\Scripts\python.exe" -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__); print('cuda_available', ok); raise SystemExit(0 if ok else 1)"
if errorlevel 1 (
    echo.
    echo CUDA is still unavailable. Check NVIDIA drivers and CUDA support, then retry.
    exit /b 1
)

echo.
echo GPU setup complete. Set EMBED_DEVICE=cuda in .env, then start the server.

endlocal
