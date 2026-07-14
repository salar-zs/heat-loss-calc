@echo off
cd /d "%~dp0"
python -m pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo Installing required packages, please wait...
    python -m pip install -r requirements.txt
)
python -m streamlit run app.py
pause
