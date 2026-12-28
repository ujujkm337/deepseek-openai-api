$ErrorActionPreference = "Stop"
$dir = Join-Path $HOME ".deepseek-openai-api\app"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$raw = "https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main"

Invoke-WebRequest -Uri "$raw/app.py" -OutFile (Join-Path $dir "app.py")
Invoke-WebRequest -Uri "$raw/requirements.txt" -OutFile (Join-Path $dir "requirements.txt")

$venv = Join-Path $dir ".venv"
if (-not (Test-Path $venv)) {
  python -m venv $venv
}
$py = Join-Path $venv "Scripts\python.exe"
$pip = Join-Path $venv "Scripts\pip.exe"
$pw = Join-Path $venv "Scripts\playwright.exe"

& $pip install -q --upgrade pip
& $pip install -q -r (Join-Path $dir "requirements.txt")
& $pw install chromium

Write-Host ""
Write-Host "Запуск DeepSeek Local OpenAI API..."
& $py (Join-Path $dir "app.py")
