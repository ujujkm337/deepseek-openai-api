import os
import json
import time
import asyncio
from contextlib import asynccontextmanager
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
        viewport={"width": 1280, "height": 820},
        args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
    )
    _PAGE = _CONTEXT.pages[0] if _CONTEXT.pages else await _CONTEXT.new_page()
    await _PAGE.goto(DEEPSEEK_URL, wait_until="domcontentloaded", timeout=60000)
    await asyncio.sleep(1.5)
    try:
        if await _PAGE.locator("textarea").count() > 0:
            print("✅ Аккаунт DeepSeek уже авторизован — API готов к работе!")
        else:
            print("ℹ️ Войди в аккаунт в открывшемся окне Chromium.")
    except Exception:
        pass
    return _PAGE


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        async with _LOCK:
            await _ensure_page()
    except Exception as e:
        print(f"Не удалось сразу открыть окно DeepSeek: {e}")
    yield


app = FastAPI(title="DeepSeek Local OpenAI API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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


@app.post("/new-chat")
async def new_chat():
    async with _LOCK:
        page = await _ensure_page()
        await page.goto(DEEPSEEK_URL, wait_until="domcontentloaded", timeout=60000)
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
async def index():
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>DeepSeek Local API</title>
<style>body{{margin:0;padding:24px;background:#0f1117;color:#e6eaf2;font-family:system-ui,sans-serif}}
code{{background:#171a23;padding:2px 6px;border-radius:4px}}
button{{background:#4f8cff;color:#fff;border:0;border-radius:6px;padding:8px 14px;cursor:pointer;font-weight:600}}</style>
</head><body>
<h2>DeepSeek Local OpenAI API работает</h2>
<p>Войди в аккаунт в открывшемся окне Chromium с <b>chat.deepseek.com</b>.</p>
<p>Base URL: <code>http://{HOST}:{PORT}/v1</code><br>
Model: <code>deepseek-web</code><br>
API Key: <code>любой</code></p>
<button onclick="fetch('/new-chat',{{method:'POST'}})">Новый чат</button>
</body></html>"""


if __name__ == "__main__":
    import uvicorn
    url = f"http://{HOST}:{PORT}"
    print("=" * 56)
    print("  DeepSeek Local OpenAI API")
    print("=" * 56)
    print("1. Сейчас откроется окно браузера с chat.deepseek.com.")
    print("2. Войди в свой аккаунт DeepSeek (один раз — сессия сохранится).")
    print("3. НЕ закрывай это окно и консоль (можно просто свернуть).")
    print("")
    print("Данные для подключения в Kilo Code / OpenCode / Cline / др.:")
    print(f"  Base URL: {url}/v1")
    print("  Model:    deepseek-web")
    print("  API Key:  любой (например, local)")
    print("")
    print(f"Статус / Новый чат: {url}")
    print("=" * 56 + "\n")
    uvicorn.run(app, host=HOST, port=PORT)
