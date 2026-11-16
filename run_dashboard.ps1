# Quick launcher for Environmental Sound Intelligence
Set-Location -Path $PSScriptRoot
Start-Process "http://localhost:8501"
& "$PSScriptRoot\.venv\Scripts\streamlit.exe" run "$PSScriptRoot\app.py"
