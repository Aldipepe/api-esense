@echo off
echo ===============================================
echo ESense SVR Manual Training Script
echo ===============================================
echo.

echo Checking Python installation...
python --version
if %errorlevel% neq 0 (
    echo Error: Python not found. Please install Python first.
    pause
    exit /b 1
)

echo.
echo Installing/updating required packages...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Error: Failed to install packages. Please check your pip installation.
    pause
    exit /b 1
)

echo.
echo Starting model training...
echo ===============================================
echo Options:
echo 1. Full training with hyperparameter tuning (recommended but slower)
echo 2. Quick training with default parameters (faster)
echo 3. Help - show all available options
echo ===============================================
set /p choice=Please choose an option (1-3): 

if "%choice%"=="1" (
    echo Running full training with hyperparameter tuning...
    python train_manual.py
) else if "%choice%"=="2" (
    echo Running quick training with default parameters...
    python train_manual.py --no-hyperparameter-tuning
) else if "%choice%"=="3" (
    echo Showing help...
    python train_manual.py --help
) else (
    echo Invalid choice. Running default training...
    python train_manual.py
)

echo.
echo ===============================================
echo Training script completed.
echo ===============================================
pause 