# deepseek-openai-api

Локальный **OpenAI-совместимый API поверх chat.deepseek.com**: Python + FastAPI + Uvicorn + Playwright.
Работает через обычный DOM веб-интерфейса DeepSeek в видимом окне Chromium — **без API-ключей DeepSeek,
без `api.deepseek.com` и без обхода капч/WAF**.

Версия 2.0: полноценный **агентский режим** — OpenAI Tool Calling (`tools`, `tool_choice`, `tool_calls`,
`role: "tool"`), настоящий **SSE-стриминг** и устойчивый парсер вызовов инструментов.

---

## Установка в одну команду

### Windows (PowerShell)
```powershell
irm https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main/install.ps1 | iex
```

### Windows (CMD)
```cmd
powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main/install.ps1 | iex"
```

### Linux / macOS
```bash
curl -fsSL https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main/install.sh | bash
```

Скрипт создаёт venv в `~/.deepseek-openai-api/app`, ставит зависимости, скачивает Chromium,
открывает окно DeepSeek и поднимает сервер на `http://127.0.0.1:3080`. Сессия DeepSeek хранится
в профиле `~/.deepseek-openai-api/browser_profile` и переживает перезапуски.

### Вручную из репозитория
```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
python app.py
```

При первом запуске войди в аккаунт DeepSeek в открывшемся окне Chromium. Окно и консоль закрывать нельзя
(можно свернуть).

---

## Подключение в клиентах

| Параметр | Значение |
|---|---|
| Base URL | `http://127.0.0.1:3080/v1` |
| API Key | любой, например `local` (или значение `API_KEY`, если он задан) |
| Model | `deepseek-web` (алиасы: `deepseek-chat`, `deepseek-reasoner`, `deepseek-coder`) |
| Страница статуса / новый чат | `http://127.0.0.1:3080` |

### Kilo Code / Cline / Roo Code (VS Code)
1. Provider: **OpenAI Compatible**.
2. Base URL: `http://127.0.0.1:3080/v1`, API Key: `local`, Model: `deepseek-web`.
3. Включи **Enable tools / Function calling** (у Cline — «Tools»), режим стриминга можно оставить включённым.

### OpenCode
`~/.config/opencode/opencode.json`:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "deepseek-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "DeepSeek Local",
      "options": { "baseURL": "http://127.0.0.1:3080/v1", "apiKey": "local" },
      "models": { "deepseek-web": { "name": "deepseek-web", "tools": true } }
    }
  },
  "model": "deepseek-local/deepseek-web"
}
```

### Cursor
Settings → Models → **OpenAI API Key** + **Override Base URL**: `http://127.0.0.1:3080/v1`, API Key `local`,
добавь модель `deepseek-web`.

### Aider
```bash
aider --openai-api-base http://127.0.0.1:3080/v1 \
      --openai-api-key local \
      --model openai/deepseek-web \
      --edit-format diff
```

> Агентские клиенты требуют поддержки `tools`. Она есть: сервер сам добавляет в промпт компактную
> инструкцию, а ответы модели с вызовом инструмента превращает в `tool_calls`.

---

## Эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/health` | `{ok, version, model, browser_open, busy, requests, tool_calling, streaming}` |
| `GET` | `/v1/models`, `/models` | список моделей (алиасы `deepseek-web` и др.) |
| `POST` | `/v1/chat/completions`, `/chat/completions` | чат, `stream: false` и `stream: true` |
| `POST` | `/new-chat` | перезагрузить страницу DeepSeek (новый диалог) |
| `GET` | `/` | HTML-страница статуса и входа |

Поддерживаются: `messages` (включая `content` частями), `tools`, `tool_choice`
(`auto` / `none` / `required` / `{"type":"function","function":{"name":...}}`),
`stream`, `stream_options.include_usage`, `usage` (оценка по символам), `Authorization: Bearer`.

### Tool Calling

Если в запросе есть `tools`, к промпту добавляется блок вида:

```
[TOOL CALLING]
You can call tools. To call a tool you MUST output exactly this block:
<<<TOOL_CALL>>>{"name":"tool_name","arguments":{...}}<<<END_TOOL_CALL>>>
Rules:
- one JSON object per block, keys: "name" and "arguments" (arguments is a JSON object);
...
Available tools:
1) read_file — Read a file from disk
   parameters: {"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}
```

Сообщения сериализуются в промпт так:

* `role: "system"` → `[SYSTEM] ...` (в начале промпта);
* `role: "user"` → `[USER] ...`;
* `role: "assistant"` с `tool_calls` → `[ASSISTANT]`, а каждый вызов в виде
  `<<<TOOL_CALL>>>{"name":...,"arguments":{...}}<<<END_TOOL_CALL>>>`;
* `role: "tool"` → `[TOOL RESULT name=<имя> id=<tool_call_id>]\n<результат>`.

### Что умеет парсер вызовов

`parse_tool_calls(text)` вырезает служебный блок из `content` и возвращает `tool_calls`
(`id = call_<timestamp>_<idx>`, `function.arguments` — **всегда валидная JSON-строка**,
`finish_reason: "tool_calls"`). Поддерживаемые форматы:

| Формат | Пример |
|---|---|
| Теги API | `<<<TOOL_CALL>>>{"name":"read_file","arguments":{"path":"app.py"}}<<<END_TOOL_CALL>>>` (объект или массив) |
| DSML (полноширинный) | `<｜DSML｜calls><｜DSML｜invoke name="read_file"><｜DSML｜parameter name="path" string="false">app.py</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜calls>` |
| DSML (с пробелами) | `< \| \| DSML \| \| calls> … < \| \| DSML \| \| invoke name="run_command"> …` |
| JSON-теги | `<ds_tool_call>{…}</ds_tool_call>`, `<tool_call>{…}</tool_call>`, `<function_call>{…}</function_call>` |
| XML-теги | `<run_command>command: ls -la</run_command>`, `<read_file>path: app.py</read_file>`, `<list_dir>path: .</list_dir>` |

Дополнительно: несколько `invoke` в одном контейнере → несколько `tool_calls`;
`string="false"` → числа/булевы/JSON-массивы/объекты; HTML-сущности `&amp; &lt; &gt; &quot;`
декодируются; `arguments` строкой (`"ls -la"`) нормализуется в JSON-объект; невалидный блок
не ломает ответ (вырезается, вызов пропускается).

### Стриминг (`stream: true`)

* Текст отдаётся чанками по мере появления в `.ds-markdown` (блок размышлений `.ds-think-content`
  исключается).
* Как только в тексте появляется начало любого маркера вызова (`<<<TOOL_CALL`, `< | | DSML`,
  `<｜DSML`, `<ds_tool_call`, `<tool_call`, `<function_call`, XML-теги), отправка текста
  **останавливается**, хвост, похожий на начало маркера, придерживается — в SSE не утекают
  служебные теги и полусобранные `<<<TOOL`.
* После окончания генерации приходит корректный `delta.tool_calls` (по индексам, с `id`,
  `function.name` и `function.arguments`), `finish_reason: "tool_calls"` и `data: [DONE]`.
* Ошибки внутри потока отдаются как `data: {"error": {...}}` и завершаются `data: [DONE]`.
* При `stream_options: {"include_usage": true}` добавляется финальный чанк с `usage`.

### Очередь и стабильность

* Все обращения к окну сериализованы через `asyncio.Lock` — параллельные запросы не смешиваются.
* Понятные логи: старт, проверка авторизации, каждый входящий запрос (модель, stream, число
  сообщений/инструментов, длина промпта), длина ответа или найденные `tool_call`.
* Понятные ошибки (HTTP 503 + `error.message`): нет `textarea` (истекла сессия), таймаут ожидания,
  закрытое окно браузера, отсутствие Playwright.

---

## Переменные окружения

При запуске через `install.ps1` / `install.sh` инсталлятор сначала спрашивает провайдера:
`1) DeepSeek` или `2) Qwen` (пустой ввод — значение по умолчанию). Переменная
`PROVIDER=deepseek|qwen` задаёт это значение по умолчанию, а `SKIP_PROVIDER_CHOICE=1` полностью
пропускает меню. Для Qwen используются `https://chat.qwen.ai`, модель по умолчанию
`qwen-web` и отдельный профиль браузера `browser_profile_qwen`. Затем инсталлятор спрашивает
браузер: `1)` встроенный Chromium или `2)` обычный Chrome через CDP. Если Qwen показывает
Access Verification, а тело проверки пустое/не отображается в окне Playwright выбери `2` —
вход и проверка завершаются в обычном Chrome, а мост подключается к нему по CDP.

| Переменная | По умолчанию | Описание |
|---|---|---|
| `PORT` | `3080` | порт сервера |
| `HOST` | `127.0.0.1` | адрес прослушивания |
| `API_KEY` | пусто | если задан — требуется `Authorization: Bearer <API_KEY>` |
| `PROVIDER` | `deepseek` | веб-провайдер: `deepseek` (`chat.deepseek.com`) или `qwen` (`chat.qwen.ai`); также работает `AI_PROVIDER`; в инсталлере задаёт пункт по умолчанию |
| `SKIP_PROVIDER_CHOICE` | пусто | `1` — не показывать меню выбора провайдера в `install.ps1` / `install.sh` |
| `SKIP_BROWSER_CHOICE` | пусто | `1` — не показывать меню выбора браузера в `install.ps1` / `install.sh` |
| `COMPUTER_USE` | `0` (`1` в инсталлерах) | добавлять в промпт инструкцию управления мышью/клавиатурой через `computer_use.py` |
| `CHAT_URL` | зависит от `PROVIDER` | адрес веб-чата; переопределяет значение по умолчанию для провайдера |
| `DEEPSEEK_URL` | пусто | устаревший алиас `CHAT_URL` (используется, если `CHAT_URL` не задан) |
| `MODEL_NAME` | `deepseek-web` / `qwen-web` | имя модели по умолчанию в зависимости от `PROVIDER` |
| `HEADLESS` | `0` | `1` — запускать Chromium без окна (вход тогда нужно выполнить заранее) |
| `DATA_DIR` | `~/.deepseek-openai-api` | каталог профиля браузера |
| `PROFILE_DIR` | `DATA_DIR/browser_profile` или `.../browser_profile_qwen` | явный каталог профиля Chromium (для Qwen по умолчанию отдельный) |
| `REQUEST_TIMEOUT` | `240` | максимум секунд на один ответ |
| `FIRST_TOKEN_TIMEOUT` | `90` | сколько ждём первый текст ответа |
| `STABLE_SECONDS` | `3.0` | сколько текст должен не меняться, чтобы считать ответ готовым |
| `POLL_INTERVAL` | `0.3` | период опроса DOM |
| `MAX_PROMPT_CHARS` | `24000` | порог предупреждения о длинном промпте |
| `DELTA_SEND` | `1` | дельта-отправка: полный контекст (инструкция инструментов + система + история) только на первом шаге или после `/new-chat`, дальше — только новые сообщения `role: "tool"` / `user` |
| `DELTA_TOOLS_REMINDER` | `1` | на дельта-шагах добавлять короткое напоминание формата `<<<TOOL_CALL>>>...` без повторной отправки всех схем инструментов |
| `BROWSER_MODE` | пусто | `cdp` — подключаться к уже открытому Chrome пользователя через CDP вместо запуска локального Chromium |
| `CDP_URL` | пусто | адрес CDP, например `http://127.0.0.1:9222`; если задан, включается режим CDP |

Управление мышью: рядом с `app.py` лежит `computer_use.py` (PyAutoGUI). Если в промпте есть
инструменты и включён `COMPUTER_USE`, модель может по просьбе пользователя вызывать через
`bash`-инструмент команды `move/click/scroll/type/hotkey/press/wait/screenshot`. Мутирующие
действия хелпер выполняет только при `COMPUTER_USE_ALLOW=1` (инструкция подставляет это сама).
Скриншот лишь сохраняет PNG — через текстовый веб-чат модель картинку не видит, поэтому клики
идут по координатам от пользователя/HTML/логов.

Для режима CDP полностью закройте Chrome и запустите его с отладочным портом, затем укажите
`BROWSER_MODE=cdp` или `CDP_URL=http://127.0.0.1:9222` перед запуском `app.py`:

```powershell
# Windows (PowerShell)
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --remote-debugging-address=127.0.0.1 https://chat.deepseek.com
$env:BROWSER_MODE = "cdp"
python app.py
```

```bash
# Linux/macOS
google-chrome --remote-debugging-port=9222 --remote-debugging-address=127.0.0.1 https://chat.deepseek.com &
BROWSER_MODE=cdp python app.py
```

Если Chrome не отдаёт отладочный порт на обычном профиле, используйте отдельный
`--user-data-dir=...` и войдите в DeepSeek один раз в этом профиле. Если подключиться через CDP
не удалось, `app.py` автоматически откатится на обычный локальный Chromium (`launch_persistent_context`,
сначала через `channel="chrome"`, затем через bundled Chromium).

---

## Тесты

```bash
python -m py_compile app.py
python test_api.py               # 74 теста, unittest, без браузера и сети
# либо, если установлен pytest:
pytest test_api.py -q
```

`test_api.py` подменяет `_collect_via_live_page` mock-ответами веб-чата и проверяет:

* DSML с пробелами (`< | | DSML | | calls>`) и полноширинный DSML, несколько `invoke`,
  `string="false"`, HTML-сущности;
* JSON-форматы `<<<TOOL_CALL>>>`, `<ds_tool_call>`, `<tool_call>`, `<function_call>` и XML-теги;
* `messages_to_prompt` с `tools`, `tool_choice` и `role: "tool"`;
* конфиг провайдеров DeepSeek/Qwen (URL, модель, селекторы DOM);
* дельта-отправка: первый шаг — полный контекст, следующие — только новые сообщения,
  сброс состояния после `/new-chat`;
* неэкранированные кавычки и многострочный код внутри JSON `<<<TOOL_CALL>>>`;
* `POST /v1/chat/completions` при `stream: false` и `stream: true`, включая отсутствие утечки
  DSML/`<<<TOOL_CALL` в SSE-поток;
* коды ошибок (400/401/503) и служебные эндпоинты.

Для тестов нужен `httpx` (уже в `requirements.txt`).

---

## Ограничения

* Это не официальный API: скорость и стабильность зависят от веб-интерфейса DeepSeek.
* Один браузер/один диалог → запросы выполняются последовательно (очередь).
* Контекст ограничен окном веб-чата: очень длинные истории и большие `tools`-схемы обрезаются
  (схемы — до ~14 000 символов, с предупреждением в логах).
* Ответы DeepSeek Web не всегда содержат вызов инструмента в ожидаемом формате — парсер покрывает
  известные варианты, остальное останется обычным текстом.

---

## Веб-песочница парсера (опционально)

В репозитории есть небольшой Next.js-интерфейс (`src/`) — **песочница парсера**: вставь ответ
DeepSeek (DSML, `<<<TOOL_CALL>>>`, XML-теги) и посмотри, что вернёт `parse_tool_calls`, плюс
история разборов в PostgreSQL.

```bash
npm install
npx drizzle-kit push      # создать таблицу истории
npm run dev               # http://localhost:3000
```

Он не нужен для работы API и не влияет на `app.py` / `install.*`.

## Лицензия
MIT
