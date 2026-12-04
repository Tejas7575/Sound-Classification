# Quick launcher for Environmental Sound Intelligence
Set-Location -Path $PSScriptRoot

# Free port 8501 if a previous background instance was left running
$existing = Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue
if ($existing) {
    $existing.OwningProcess | Select-Object -Unique | ForEach-Object {
        Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue
    }
}

Start-Process "http://localhost:8501"
& "$PSScriptRoot\.venv\Scripts\python.exe" -m streamlit run "$PSScriptRoot\app.py"
