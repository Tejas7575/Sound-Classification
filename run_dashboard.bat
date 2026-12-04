@echo off
cd /d "%~dp0"
echo ============================================================
echo Launching Environmental Sound Intelligence Dashboard...
echo ============================================================

REM Free port 8501 if a previous background instance was left running
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8501 "') do taskkill /f /pid %%a >nul 2>&1

timeout /t 1 /nobreak >nul
start "" http://localhost:8501
".\.venv\Scripts\python.exe" -m streamlit run app.py
pause
