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
$env:COMPUTER_USE = "1"
Write-Host "Управление мышью (computer_use.py): включено"

# --- Выбор браузера: встроенный Chromium или обычный Chrome через CDP ---
$browserChoiceDefault = "1"
if ($env:BROWSER_MODE -eq "cdp" -or $env:CDP_URL) { $browserChoiceDefault = "2" }
if ($env:SKIP_BROWSER_CHOICE -notin @("1", "true", "yes", "on")) {
  Write-Host ""
  Write-Host "Выберите браузер:"
  Write-Host "  1) Встроенный Chromium — отдельное окно Playwright"
  Write-Host "  2) Мой обычный Chrome (CDP) — логин и проверки как в обычном браузере"
  while ($true) {
    $browserChoice = (Read-Host "Введите 1 или 2 [$browserChoiceDefault]").Trim()
    if ($browserChoice -eq "") { $browserChoice = $browserChoiceDefault; break }
    if ($browserChoice -in @("1", "2")) { break }
    if ($browserChoice -match '^(?i)(cdp|chrome)$') { $browserChoice = "2"; break }
    Write-Host "Не понял выбор. Введите 1 или 2."
  }
} else {
  $browserChoice = $browserChoiceDefault
}
if ($browserChoice -eq "2") {
  $env:BROWSER_MODE = "cdp"
  if (-not $env:CDP_URL) { $env:CDP_URL = "http://127.0.0.1:9222" }
  $cdpPort = "9222"
  if ($env:CDP_URL -match ':(\d+)') { $cdpPort = $Matches[1] }
  Write-Host ""
  Write-Host "Режим браузера: обычный Chrome через CDP ($env:CDP_URL)"
  $cdpReady = $false
  try {
    $null = Invoke-WebRequest -Uri "$($env:CDP_URL)/json/version" -UseBasicParsing -TimeoutSec 2
    $cdpReady = $true
  } catch {
    $cdpReady = $false
  }
  if (-not $cdpReady) {
    $chromePaths = @(
      "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
      "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
      "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    )
    $chromeExe = $chromePaths | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if ($chromeExe) {
      $cdpProfile = Join-Path $HOME ".deepseek-openai-api\chrome_cdp_profile"
      New-Item -ItemType Directory -Force -Path $cdpProfile | Out-Null
      Write-Host "Открываю обычный Chrome с отладочным портом $cdpPort (профиль: $cdpProfile)..."
      Write-Host "В этом окне при необходимости нажми «Войти» и заверши проверку вручную."
      Start-Process -FilePath $chromeExe -ArgumentList "--remote-debugging-port=$cdpPort --remote-debugging-address=127.0.0.1 --user-data-dir=`"$cdpProfile`" $chatUrl"
      Start-Sleep -Seconds 2
    } else {
      Write-Host "Chrome не найден в стандартных путях. Запусти его вручную с флагом --remote-debugging-port=$cdpPort, затем повтори."
    }
  } else {
    Write-Host "Chrome с CDP уже доступен."
  }
} else {
  Remove-Item Env:BROWSER_MODE -ErrorAction SilentlyContinue
  Remove-Item Env:CDP_URL -ErrorAction SilentlyContinue
  Write-Host ""
  Write-Host "Режим браузера: встроенный Chromium (Playwright)"
}

$dir = Join-Path $HOME ".deepseek-openai-api\app"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$raw = "https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main"
$t = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()

Get-NetTCPConnection -LocalPort 3080 -ErrorAction SilentlyContinue | ForEach-Object {
  Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
}

Invoke-WebRequest -Uri "$raw/app.py?t=$t" -OutFile (Join-Path $dir "app.py")
Invoke-WebRequest -Uri "$raw/requirements.txt?t=$t" -OutFile (Join-Path $dir "requirements.txt")
Invoke-WebRequest -Uri "$raw/computer_use.py?t=$t" -OutFile (Join-Path $dir "computer_use.py")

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
