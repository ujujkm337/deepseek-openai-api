# DeepSeek Local OpenAI API

Запуск в одну команду на Windows или Linux — сам скачает зависимости, Chromium и откроет страницу входа в браузере.

## Windows (PowerShell)
```powershell
irm https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main/install.ps1 | iex
```

## Windows (CMD)
```cmd
powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main/install.ps1 | iex"
```

## Linux / macOS
```bash
curl -fsSL https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main/install.sh | bash
```

## Подключение в любом OpenAI-совместимом клиенте
- **Base URL:** `http://127.0.0.1:3080/v1`
- **API Key:** любой (например, `local`)
- **Model:** `deepseek-web`
- **Страница входа:** `http://127.0.0.1:3080`
