@echo off
setlocal

set SCRIPT_DIR=%~dp0
set PROJECT_PATH=C:\Users\Dell\OneDrive\Desktop\image_generation\image_generation
set PYTHON_PATH=E:\venvs\image_generation\Scripts\python.exe

cd /d "%PROJECT_PATH%"

echo Checking CUDA support in the image_generation virtual environment...
"%PYTHON_PATH%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
	echo CUDA-enabled PyTorch not detected. Installing GPU build...
	"%PYTHON_PATH%" -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
	if errorlevel 1 (
		echo Failed to install CUDA-enabled PyTorch.
		pause
		exit /b 1
	)
)

echo Starting image API...
powershell -NoExit -ExecutionPolicy Bypass -File "%SCRIPT_DIR%start_image_api.ps1"
