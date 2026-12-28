$ErrorActionPreference = "Stop"

# --- Сначала выбор провайдера: DeepSeek или Qwen ---
$providerId = ""
if ($env:PROVIDER) { $providerId = $env:PROVIDER }
elseif ($env:AI_PROVIDER) { $providerId = $env:AI_PROVIDER }
$providerId = $providerId.Trim().ToLowerInvariant()
$defaultProvider = "deepseek"
if ($providerId -eq "qwen") { $defaultProvider = "qwen" }
$defaultNumber = "1"
if ($defaultProvider -eq "qwen") { $defaultNumber = "2" }
$menuUsed = $false
if ($env:SKIP_PROVIDER_CHOICE -notin @("1", "true", "yes", "on")) {
  $menuUsed = $true
  Write-Host ""
  Write-Host "Выберите веб-интерфейс, через который работать:"
  Write-Host "  1) DeepSeek — https://chat.deepseek.com"
  Write-Host "  2) Qwen     — https://chat.qwen.ai"
  while ($true) {
    $choice = (Read-Host "Введите 1 или 2 [$defaultNumber]").Trim()
    if ($choice -eq "") { $providerId = $defaultProvider; break }
    if ($choice -eq "1" -or $choice -match '^(?i)deepseek$') { $providerId = "deepseek"; break }
    if ($choice -eq "2" -or $choice -match '^(?i)qwen$') { $providerId = "qwen"; break }
    Write-Host "Не понял выбор. Введите 1 — DeepSeek, 2 — Qwen."
  }
} else {
  $providerId = $defaultProvider
}
$env:PROVIDER = $providerId
if ($providerId -eq "qwen") {
  $providerLabel = "Qwen"
  if ($menuUsed -or (-not $env:CHAT_URL -and -not $env:DEEPSEEK_URL)) { $env:CHAT_URL = "https://chat.qwen.ai" }
  if ($menuUsed -or -not $env:MODEL_NAME) { $env:MODEL_NAME = "qwen-web" }
} else {
  $providerId = "deepseek"
  $env:PROVIDER = "deepseek"
  $providerLabel = "DeepSeek"
  if ($menuUsed -or (-not $env:CHAT_URL -and -not $env:DEEPSEEK_URL)) { $env:CHAT_URL = "https://chat.deepseek.com" }
  if ($menuUsed -or -not $env:MODEL_NAME) { $env:MODEL_NAME = "deepseek-web" }
}
$chatUrl = $env:CHAT_URL
if (-not $chatUrl) { $chatUrl = $env:DEEPSEEK_URL }
Write-Host ""
Write-Host "Выбран провайдер: $providerLabel ($chatUrl), модель: $env:MODEL_NAME"

$dir = Join-Path $HOME ".deepseek-openai-api\app"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$raw = "https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main"
$t = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()

Get-NetTCPConnection -LocalPort 3080 -ErrorAction SilentlyContinue | ForEach-Object {
  Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
}

Invoke-WebRequest -Uri "$raw/app.py?t=$t" -OutFile (Join-Path $dir "app.py")
Invoke-WebRequest -Uri "$raw/requirements.txt?t=$t" -OutFile (Join-Path $dir "requirements.txt")

$venv = Join-Path $dir ".venv"
if (-not (Test-Path $venv)) {
  python -m venv $venv
}
$py = Join-Path $venv "Scripts\python.exe"
$pw = Join-Path $venv "Scripts\playwright.exe"

& $py -m pip install -q --upgrade pip
& $py -m pip install -q -r (Join-Path $dir "requirements.txt")
& $pw install chromium

Write-Host ""
Write-Host "Запуск $providerLabel Local OpenAI API..."
& $py (Join-Path $dir "app.py")
