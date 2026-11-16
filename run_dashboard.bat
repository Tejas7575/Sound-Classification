@echo off
cd /d "%~dp0"
echo ============================================================
echo Launching Environmental Sound Intelligence Dashboard...
echo ============================================================
timeout /t 1 /nobreak >nul
start "" http://localhost:8501
".\.venv\Scripts\streamlit.exe" run app.py
pause
