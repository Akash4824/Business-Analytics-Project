@echo off
title Enterprise Business Analytics Studio
echo ===================================================
echo   Enterprise Business Analytics Studio (Streamlit)
echo ===================================================
echo.

cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)

python -c "import streamlit, plotly, pandas, sklearn, openpyxl, scipy" >nul 2>nul
if errorlevel 1 (
    echo Installing required packages from requirements.txt...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed.
        pause
        exit /b 1
    )
)

echo Launching application in your default browser...
python -m streamlit run app.py
pause
