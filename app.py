import os
import json
import time
import asyncio
import base64
import webbrowser
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

PORT = int(os.environ.get("PORT", "3080"))
HOST = os.environ.get("HOST", "127.0.0.1")
API_KEY = os.environ.get("API_KEY", "").strip()
DEEPSEEK_URL = os.environ.get("DEEPSEEK_URL", "https://chat.deepseek.com").strip()
DATA_DIR = os.path.join(os.path.expanduser("~"), ".deepseek-openai-api")
PROFILE_DIR = os.path.join(DATA_DIR, "browser_profile")
os.makedirs(PROFILE_DIR, exist_ok=True)

app = FastAPI(title="DeepSeek OpenAI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_LOCK = asyncio.Lock()
_PW = None
_CONTEXT = None
_PAGE = None


async def _ensure_page():
    global _PW, _CONTEXT, _PAGE
    from playwright.async_api import async_playwright

    if _PAGE is not None and not _PAGE.is_closed():
        return _PAGE

    if _PW is None:
        _PW = await async_playwright().start()

    _CONTEXT = await _PW.chromium.launch_persistent_context(
        user_data_dir=PROFILE_DIR,
        headless=False,
        viewport={"width": 1280, "height": 800},
        args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
    )
    _PAGE = _CONTEXT.pages[0] if _CONTEXT.pages else await _CONTEXT.new_page()
    await _PAGE.goto(DEEPSEEK_URL, wait_until="domcontentloaded", timeout=60000)
    await asyncio.sleep(1.5)
    return _PAGE


def _check_auth(request: Request):
    if not API_KEY:
        return
    auth = request.headers.get("authorization", "")
    if auth != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def _messages_to_prompt(messages):
    if not messages:
        return ""
    if len(messages) == 1 and isinstance(messages[0].get("content"), str):
        return messages[0]["content"]
    parts = []
    for m in messages:
        role = str(m.get("role", "user")).upper()
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        if content:
            parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts)


async def _send_via_live_page(prompt: str) -> str:
    async with _LOCK:
        page = await _ensure_page()
        await page.wait_for_selector("textarea", timeout=30000)
        prev_count = await page.locator(".ds-markdown").count()
        await page.fill("textarea", prompt)
        await page.keyboard.press("Enter")

        last_text = ""
        stable_since = time.time()
        deadline = time.time() + 180
        while time.time() < deadline:
            await asyncio.sleep(0.5)
            count = await page.locator(".ds-markdown").count()
            if count > prev_count:
                text = (await page.locator(".ds-markdown").last.inner_text()).strip()
                if text != last_text:
                    last_text = text
                    stable_since = time.time()
                elif last_text and (time.time() - stable_since) >= 2.5:
                    break
        return last_text or "(empty response)"


async def _shot_b64(page) -> str:
    raw = await page.screenshot(type="png")
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


@app.get("/health")
async def health():
    return {"ok": True, "browser_open": _PAGE is not None and not _PAGE.is_closed()}


@app.get("/v1/models")
@app.get("/models")
async def list_models(request: Request):
    _check_auth(request)
    return {
        "object": "list",
        "data": [{"id": "deepseek-web", "object": "model", "created": 1700000000, "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    _check_auth(request)
    body = await request.json()
    model = body.get("model", "deepseek-web")
    stream = bool(body.get("stream", False))
    prompt = _messages_to_prompt(body.get("messages", []))
    if not prompt.strip():
        return JSONResponse({"error": {"message": "Empty messages"}}, status_code=400)

    try:
        reply = await _send_via_live_page(prompt)
    except Exception as e:
        return JSONResponse({"error": {"message": f"Playwright error: {e}"}}, status_code=502)

    cid = f"chatcmpl-{int(time.time() * 1000)}"
    created = int(time.time())

    if stream:
        async def gen():
            chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            done = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/ui/action")
async def ui_action(request: Request):
    body = await request.json()
    act = body.get("action")
    try:
        async with _LOCK:
            page = await _ensure_page()
            if act == "open":
                msg = f"Открыто: {page.url}"
            elif act == "click":
                x = float(body.get("x", 0))
                y = float(body.get("y", 0))
                await page.mouse.click(x, y)
                await asyncio.sleep(0.8)
                msg = f"Клик ({int(x)}, {int(y)}) | {page.url}"
            elif act == "type":
                await page.keyboard.type(str(body.get("text", "")))
                await asyncio.sleep(0.3)
                msg = "Текст введён"
            elif act == "enter":
                await page.keyboard.press("Enter")
                await asyncio.sleep(1.2)
                msg = f"Enter | {page.url}"
            elif act == "newchat":
                await page.goto(DEEPSEEK_URL, wait_until="domcontentloaded", timeout=60000)
                await asyncio.sleep(1.0)
                msg = "Новый чат открыт"
            else:
                return JSONResponse({"error": "Unknown action"}, status_code=400)
            img = await _shot_b64(page)
            return {"ok": True, "message": msg, "image": img}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


INDEX_HTML = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>DeepSeek Local OpenAI API</title>
<style>
  body{{margin:0;padding:16px;background:#0f1117;color:#e6eaf2;font-family:system-ui,sans-serif;font-size:14px}}
  h2{{margin:0 0 8px}}
  .info{{padding:10px 12px;background:#171a23;border:1px solid #262b38;border-radius:8px;margin-bottom:10px}}
  code{{background:#0f1117;padding:2px 6px;border-radius:4px}}
  .row{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}}
  input{{background:#171a23;color:#e6eaf2;border:1px solid #262b38;border-radius:6px;padding:7px 10px;min-width:220px}}
  button{{background:#4f8cff;color:#fff;border:0;border-radius:6px;padding:8px 12px;cursor:pointer;font-weight:600}}
  button.sec{{background:#262b38}}
  #status{{padding:6px 10px;background:#171a23;border:1px solid #262b38;border-radius:6px;margin-bottom:10px;font-family:monospace}}
  #screen{{max-width:100%;border:1px solid #262b38;border-radius:6px;cursor:crosshair;display:block;background:#000}}
</style>
</head>
<body>
  <h2>DeepSeek Local OpenAI API</h2>
  <div class="info">
    Base URL: <code>http://{HOST}:{PORT}/v1</code> &nbsp;|&nbsp; Model: <code>deepseek-web</code> &nbsp;|&nbsp; API Key: любой
  </div>
  <div class="row">
    <button onclick="act('open')">Открыть / Обновить экран</button>
    <button class="sec" onclick="act('newchat')">Новый чат</button>
  </div>
  <div id="status">Нажми «Открыть / Обновить экран» и войди в аккаунт DeepSeek. Сессия сохраняется автоматически.</div>
  <div class="row">
    <input id="txt" type="text" placeholder="Текст (email / пароль / код)" style="flex:1">
    <button onclick="act('type',{{text:document.getElementById('txt').value}})">Ввести</button>
    <button class="sec" onclick="act('enter')">Enter</button>
  </div>
  <img id="screen" width="1280" alt="Экран браузера появится здесь" />
<script>
const statusEl = document.getElementById('status');
const screenEl = document.getElementById('screen');
async function act(action, extra={{}}) {{
  statusEl.textContent = 'Выполняю: ' + action + '...';
  try {{
    const r = await fetch('/ui/action', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ action, ...extra }})
    }});
    const d = await r.json();
    if (!r.ok || !d.ok) {{
      statusEl.textContent = 'Ошибка: ' + (d.detail || d.error || r.status);
      return;
    }}
    if (d.image) screenEl.src = d.image;
    statusEl.textContent = d.message || 'OK';
  }} catch (e) {{
    statusEl.textContent = 'Ошибка сети: ' + e;
  }}
}}
screenEl.addEventListener('click', (e) => {{
  if (!screenEl.naturalWidth) return;
  const rect = screenEl.getBoundingClientRect();
  const x = (e.clientX - rect.left) * (screenEl.naturalWidth / rect.width);
  const y = (e.clientY - rect.top) * (screenEl.naturalHeight / rect.height);
  act('click', {{ x, y }});
}});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return INDEX_HTML


if __name__ == "__main__":
    import uvicorn
    url = f"http://{HOST}:{PORT}"
    print(f"\n=== DeepSeek Local OpenAI API ===")
    print(f"Открой в любом браузере для входа: {url}")
    print(f"Base URL для программ:             {url}/v1")
    print(f"Model:                             deepseek-web\n")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    uvicorn.run(app, host=HOST, port=PORT)
