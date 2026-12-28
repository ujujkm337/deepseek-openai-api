"""Local OpenAI API (v2) — локальный OpenAI-совместимый шлюз к веб-чату DeepSeek/Qwen.

Работа идёт через обычный DOM веб-интерфейса выбранного провайдера (PROVIDER=deepseek|qwen) в видимом окне Chromium
(Playwright, persistent profile). Никаких API-ключей провайдера, официальных API
и обхода капч/WAF — только то, что видно на странице.

Возможности:
  * GET  /health, GET /v1/models, POST /v1/chat/completions, POST /new-chat, GET /
  * OpenAI Tool Calling: tools, tool_choice, tool_calls, role="tool"
  * устойчивый парсер вызовов инструментов: <<<TOOL_CALL>>>, DSML (полноширинный
    и с пробелами), <ds_tool_call>, <tool_call>, <function_call>, XML-теги
  * настоящий SSE-стриминг текста по мере появления в DOM чата (.ds-markdown / .qwen-markdown)
    (без утечки служебных тегов в поток)
  * очередь запросов (asyncio.Lock) — параллельные вызовы не смешиваются в одном окне
"""
from __future__ import annotations

import ast
import asyncio
import html
import json
import os
import re
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Iterable, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

VERSION = "2.0.0"


def _provider_config(provider: str | None) -> dict[str, Any]:
    """Возвращает настройки веб-провайдера (DeepSeek или Qwen) по его id."""
    p = str(provider or "deepseek").strip().lower()
    if p == "qwen":
        return {
            "name": "qwen",
            "label": "Qwen",
            "url": "https://chat.qwen.ai",
            "model": "qwen-web",
            "model_aliases": ("qwen-web", "qwen-chat", "qwen-coder", "qwen-plus", "qwen-max"),
            "input_selector": "textarea.message-input-textarea",
            "answer_count_selector": ".chat-response-message",
            "send_button_selectors": (
                ".message-input-right-button-send button.send-button",
                ".chat-prompt-send-button button.send-button",
                "button.send-button",
            ),
            "profile_dir_name": "browser_profile_qwen",
        }
    return {
        "name": "deepseek",
        "label": "DeepSeek",
        "url": "https://chat.deepseek.com",
        "model": "deepseek-web",
        "model_aliases": ("deepseek-web", "deepseek-chat", "deepseek-reasoner", "deepseek-coder"),
        "input_selector": "textarea",
        "answer_count_selector": ".ds-markdown",
        "send_button_selectors": (),
        "profile_dir_name": "browser_profile",
    }


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------
PORT = int(os.environ.get("PORT", "3080"))
HOST = os.environ.get("HOST", "127.0.0.1")
API_KEY = os.environ.get("API_KEY", "").strip()
_PROVIDER_RAW = os.environ.get("PROVIDER", os.environ.get("AI_PROVIDER", "deepseek"))
_PROVIDER_CFG = _provider_config(_PROVIDER_RAW)
PROVIDER = str(_PROVIDER_CFG["name"])
PROVIDER_LABEL = str(_PROVIDER_CFG["label"])
CHAT_URL = (
    os.environ.get("CHAT_URL") or os.environ.get("DEEPSEEK_URL") or str(_PROVIDER_CFG["url"])
).strip()
DEEPSEEK_URL = CHAT_URL  # обратная совместимость со старым именем переменной
DEFAULT_MODEL = os.environ.get("MODEL_NAME", str(_PROVIDER_CFG["model"])).strip() or str(
    _PROVIDER_CFG["model"]
)
HEADLESS = os.environ.get("HEADLESS", "0").strip().lower() in ("1", "true", "yes", "on")
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.expanduser("~"), ".deepseek-openai-api"))
PROFILE_DIR = (
    os.environ.get("PROFILE_DIR", os.path.join(DATA_DIR, str(_PROVIDER_CFG["profile_dir_name"]))).strip()
    or os.path.join(DATA_DIR, str(_PROVIDER_CFG["profile_dir_name"]))
)
os.makedirs(PROFILE_DIR, exist_ok=True)

REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "240"))       # максимум на один ответ
FIRST_TOKEN_TIMEOUT = float(os.environ.get("FIRST_TOKEN_TIMEOUT", "90"))  # сколько ждём первый текст
STABLE_SECONDS = float(os.environ.get("STABLE_SECONDS", "3.0"))          # сколько текста должно не меняться
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "0.3"))
MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "24000"))

MODEL_ALIASES = tuple(_PROVIDER_CFG["model_aliases"])
INPUT_SELECTOR = str(_PROVIDER_CFG["input_selector"])
ANSWER_COUNT_SELECTOR = str(_PROVIDER_CFG["answer_count_selector"])
SEND_BUTTON_SELECTORS = tuple(_PROVIDER_CFG.get("send_button_selectors", ()))

# Дельта-отправка: на первом сообщении (или после /new-chat) шлём весь контекст
# (инструкция инструментов + система + история), на следующих шагах — только новые
# сообщения (role="tool" / новая реплика user). Это убирает дублирование ~28 КБ схем
# инструментов и истории в один живой чат на каждом шаге агента.
DELTA_SEND = os.environ.get("DELTA_SEND", "1").strip().lower() not in ("0", "false", "no", "off")
# На дельта-шагах — короткое напоминание о формате вызова инструментов (без 27 схем),
# чтобы цикл агента не «забывал» формат. Отключи (0), если нужны строго только новые сообщения.
DELTA_TOOLS_REMINDER = os.environ.get("DELTA_TOOLS_REMINDER", "1").strip().lower() not in ("0", "false", "no", "off")
# Управление мышью/клавиатурой через bash-инструмент Kilo (computer_use.py рядом с app.py).
# Инсталлеры включают это по умолчанию; сам хелпер дополнительно требует COMPUTER_USE_ALLOW=1.
COMPUTER_USE = os.environ.get("COMPUTER_USE", "0").strip().lower() not in ("0", "false", "no", "off")

# Подключение к УЖЕ ОТКРЫТОМУ браузеру пользователя через CDP (Chrome DevTools Protocol).
# Включается при BROWSER_MODE=cdp или непустом CDP_URL. Если подключиться не удалось —
# происходит автоматический откат на локальный Chromium (запасной режим).
_CDP_URL_RAW = os.environ.get("CDP_URL", "").strip()
_CDP_MODE = os.environ.get("BROWSER_MODE", "").strip().lower() == "cdp"
CDP_URL = _CDP_URL_RAW or ("http://127.0.0.1:9222" if _CDP_MODE else "")

_LOCK = asyncio.Lock()
_PLAYWRIGHT = None
_BROWSER = None          # для режима CDP (connect_over_cdp)
_CONTEXT = None
_PAGE = None
_REQUEST_COUNT = 0
_PRIMED_COUNT = 0        # сколько сообщений уже отправлено в текущий живой чат
_PRIMED_URL = ""         # URL чата после успешной отправки (для сброса дельты при смене чата)


class DeepSeekUIError(RuntimeError):
    """Понятная ошибка работы с окном DeepSeek (нет textarea, таймаут, окно закрыто)."""


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------------------
# Маркеры вызовов инструментов
# ---------------------------------------------------------------------------
TOOL_CALL_OPEN = "<<<TOOL_CALL>>>"
TOOL_CALL_CLOSE = "<<<END_TOOL_CALL>>>"

# Маркеры, по которым стриминг перестаёт отдавать текст (начало вызова инструмента).
_STREAM_LITERAL_MARKERS = (
    "<<<TOOL_CALL",
    "<ds_tool_call",
    "<tool_call",
    "<function_call",
    "<run_command",
    "<read_file",
    "<list_dir",
)
_DSML_STREAM_RE = re.compile(r"<\s*[|｜]\s*(?:[|｜]\s*)?DSML", re.IGNORECASE)
_DSML_PARTIAL_TAIL_RE = re.compile(r"<\s*[|｜]\s*(?:[|｜]\s*)?(?:D(?:S(?:M)?)?)?$", re.IGNORECASE)


def _find_stream_marker(text: str) -> int:
    """Индекс первого маркера вызова инструмента в тексте (-1, если маркеров нет)."""
    if not text:
        return -1
    lower = text.lower()
    best = -1
    for marker in _STREAM_LITERAL_MARKERS:
        idx = lower.find(marker.lower())
        if idx != -1 and (best == -1 or idx < best):
            best = idx
    match = _DSML_STREAM_RE.search(text)
    if match is not None and (best == -1 or match.start() < best):
        best = match.start()
    return best


def _hold_back_index(text: str) -> int:
    """Индекс, с которого хвост текста может оказаться началом маркера.

    Нужен, чтобы не отправить в SSE «<<<TOOL» или «< | | DS» до того, как станет
    понятно, маркер это или обычный текст.
    """
    if not text:
        return -1
    window = 40
    start = max(0, len(text) - window)
    tail = text[start:]
    lower_tail = tail.lower()
    best = -1
    for marker in _STREAM_LITERAL_MARKERS:
        ml = marker.lower()
        for k in range(min(len(ml) - 1, len(lower_tail)), 0, -1):
            if lower_tail.endswith(ml[:k]):
                idx = start + len(lower_tail) - k
                if best == -1 or idx < best:
                    best = idx
                break
    match = _DSML_PARTIAL_TAIL_RE.search(tail)
    if match is not None:
        idx = start + match.start()
        if best == -1 or idx < best:
            best = idx
    return best


class StreamGuard:
    """Превращает растущие снапшоты текста в дельты и глушит вывод после начала маркера."""

    def __init__(self) -> None:
        self.sent = ""
        self.suppressed = False
        self.marker_index: Optional[int] = None

    def feed(self, raw: str) -> str:
        if not raw or self.suppressed:
            return ""
        if self.sent and not raw.startswith(self.sent):
            # DOM иногда перерисовывает блок целиком — откатываемся к общему префиксу.
            common = 0
            limit = min(len(raw), len(self.sent))
            while common < limit and raw[common] == self.sent[common]:
                common += 1
            self.sent = self.sent[:common]
        marker = _find_stream_marker(raw)
        if marker != -1:
            self.suppressed = True
            self.marker_index = marker
            if marker > len(self.sent):
                delta = raw[len(self.sent):marker]
                self.sent = raw[:marker]
                return delta
            return ""
        hold = _hold_back_index(raw)
        stop = len(raw) if hold == -1 else hold
        if stop <= len(self.sent):
            return ""
        delta = raw[len(self.sent):stop]
        self.sent = raw[:stop]
        return delta


# ---------------------------------------------------------------------------
# Разбор JSON / аргументов
# ---------------------------------------------------------------------------
_MISSING = object()


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _lenient_json_string(s: str) -> str:
    """Восстанавливает JSON со «сломанными» строками.

    Главная проблема ответов DeepSeek Web — неэкранированные кавычки внутри значений
    (например, в ``command`` / ``content`` / ``patch`` / ``code``). Сканер идёт посимвольно
    и считает ``"`` внутри строки литеральной (экранирует её), если сразу за ней нет
    структурного символа (``, : } ]``) или конца строки — иначе это закрывающая кавычка.

    Пример реального сбоя:
        {"command":""hi" | Set-Content -Path x -Encoding utf8"}
      -> {"command":"\\"hi\\" | Set-Content -Path x -Encoding utf8"}
    Корректный JSON на входе возвращается без изменений.
    """
    out: list[str] = []
    in_string = False
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if in_string:
            if c == "\\":
                out.append(c)
                if i + 1 < n:
                    out.append(s[i + 1])
                    i += 2
                    continue
                i += 1
                continue
            if c == '"':
                j = i + 1
                while j < n and s[j] in " \t\r\n":
                    j += 1
                if j >= n or s[j] in ",:}]":
                    out.append('"')
                    in_string = False
                else:
                    out.append('\\"')
                i += 1
                continue
            out.append(c)
            i += 1
            continue
        if c == '"':
            out.append('"')
            in_string = True
            i += 1
            continue
        out.append(c)
        i += 1
    if in_string:
        out.append('"')
    return "".join(out)


class _LenientJsonParser:
    """Рекурсивный lenient-парсер JSON с бэктрекингом для строк.

    Нужен для сложного кода в ``edit``/``write``/``patch``: внутри строковых значений
    встречаются неэкранированные кавычки, сырые переводы строк и невалидные escape-ы
    (например, ``C:\\Users\\...``). Парсер перебирает кандидатов на закрывающую кавычку
    строки и выбирает тот, который позволяет всему документу распарситься до конца.
    """

    def __init__(self, text: str) -> None:
        self.s = text
        self.n = len(text)

    def parse(self) -> Any:
        for value, end in self._value(0):
            if self._ws(end) == self.n:
                return value
        raise ValueError("not lenient JSON")

    def _ws(self, pos: int) -> int:
        s = self.s
        n = self.n
        while pos < n and s[pos] in " \t\r\n":
            pos += 1
        return pos

    def _value(self, pos: int):
        pos = self._ws(pos)
        if pos >= self.n:
            return
        c = self.s[pos]
        if c == "{":
            yield from self._object(pos)
        elif c == "[":
            yield from self._array(pos)
        elif c == '"':
            yield from self._string(pos)
        elif c == "t" and self.s.startswith("true", pos):
            yield True, pos + 4
        elif c == "f" and self.s.startswith("false", pos):
            yield False, pos + 5
        elif c == "n" and self.s.startswith("null", pos):
            yield None, pos + 4
        elif c == "-" or c.isdigit():
            m = re.match(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", self.s[pos:])
            if m:
                raw = m.group(0)
                value: Any = float(raw) if any(ch in raw for ch in ".eE") else int(raw)
                yield value, pos + len(raw)

    def _string(self, pos: int):
        candidates: list[int] = []
        structural: list[int] = []
        i = pos + 1
        while i < self.n:
            if self.s[i] == '"':
                backslashes = 0
                j = i - 1
                while j > pos and self.s[j] == "\\":
                    backslashes += 1
                    j -= 1
                if backslashes % 2 == 0:
                    candidates.append(i)
                    nxt = self._ws(i + 1)
                    if nxt >= self.n or self.s[nxt] in ",:}]":
                        structural.append(i)
            i += 1
        structural_set = set(structural)
        ordered = structural + [q for q in candidates if q not in structural_set]
        for q in ordered:
            yield self._decode_string(pos + 1, q), q + 1

    def _decode_string(self, start: int, end: int) -> str:
        out: list[str] = []
        s = self.s
        i = start
        simple = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
        while i < end:
            c = s[i]
            if c != "\\":
                out.append(c)
                i += 1
                continue
            if i + 1 >= end:
                out.append("\\")
                i += 1
                continue
            nxt = s[i + 1]
            if nxt == "u" and i + 6 <= end:
                hexpart = s[i + 2 : i + 6]
                if len(hexpart) == 4 and all(h in "0123456789abcdefABCDEF" for h in hexpart):
                    code = int(hexpart, 16)
                    # Суррогатная пара \uD83D\uDE00 -> один кодпоинт.
                    if 0xD800 <= code <= 0xDBFF and s[i + 6 : i + 8] == "\\u" and i + 12 <= end:
                        low_hex = s[i + 8 : i + 12]
                        if len(low_hex) == 4 and all(h in "0123456789abcdefABCDEF" for h in low_hex):
                            low = int(low_hex, 16)
                            if 0xDC00 <= low <= 0xDFFF:
                                out.append(chr(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)))
                                i += 12
                                continue
                    out.append(chr(code))
                    i += 6
                    continue
            if nxt in simple:
                out.append(simple[nxt])
            else:
                # Невалидный escape (например, \U в пути) — оставляем как литеральный бэкслеш.
                out.append("\\" + nxt)
            i += 2
        return "".join(out)

    def _object(self, pos: int):
        start = self._ws(pos + 1)
        if start < self.n and self.s[start] == "}":
            yield {}, start + 1
            return
        yield from self._object_members(start, {})

    def _object_members(self, pos: int, obj: dict[str, Any]):
        pos = self._ws(pos)
        if pos >= self.n or self.s[pos] != '"':
            return
        for key, key_end in self._string(pos):
            colon = self._ws(key_end)
            if colon >= self.n or self.s[colon] != ":":
                continue
            for value, value_end in self._value(colon + 1):
                after = self._ws(value_end)
                new_obj = dict(obj)
                new_obj[key] = value
                if after < self.n and self.s[after] == "}":
                    yield new_obj, after + 1
                elif after < self.n and self.s[after] == ",":
                    nxt = self._ws(after + 1)
                    if nxt < self.n and self.s[nxt] == "}":
                        yield new_obj, nxt + 1
                    elif nxt < self.n and self.s[nxt] == '"':
                        yield from self._object_members(nxt, new_obj)

    def _array(self, pos: int):
        start = self._ws(pos + 1)
        if start < self.n and self.s[start] == "]":
            yield [], start + 1
            return
        yield from self._array_items(start, [])

    def _array_items(self, pos: int, items: list[Any]):
        for value, value_end in self._value(pos):
            after = self._ws(value_end)
            new_items = items + [value]
            if after < self.n and self.s[after] == "]":
                yield new_items, after + 1
            elif after < self.n and self.s[after] == ",":
                nxt = self._ws(after + 1)
                if nxt < self.n and self.s[nxt] == "]":
                    yield new_items, nxt + 1
                else:
                    yield from self._array_items(nxt, new_items)


def _lenient_parse_json(s: str) -> Any:
    """Парсит весь документ как lenient JSON или бросает ValueError."""
    return _LenientJsonParser(s).parse()


def _repair_unescaped_quotes(s: str) -> str:
    """Чинит типичный баг DeepSeek Web: неэкранированные кавычки внутри значения 'command'."""
    def _fix(m: re.Match[str]) -> str:
        prefix, val, suffix = m.group(1), m.group(2), m.group(3)
        fixed = re.sub(r'(?<!\\)"', r'\\"', val)
        return f"{prefix}{fixed}{suffix}"

    return re.sub(
        r'("(?:command|cmd|content|text)"\s*:\s*")([\s\S]*?)("\s*(?:,\s*"[A-Za-z_][A-Za-z0-9_-]*"\s*:|}))',
        _fix,
        s,
    )


def _try_json(text: Any) -> Any:
    """Пытается распарсить JSON (с ограждениями, хвостовыми запятыми, python-литералы)."""
    if not isinstance(text, str):
        return _MISSING
    s = text.strip()
    if not s:
        return _MISSING
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return json.loads(_lenient_json_string(s))
    except Exception:
        pass
    try:
        repaired = _repair_unescaped_quotes(s)
        if repaired != s:
            return json.loads(repaired)
    except Exception:
        pass
    try:
        return _lenient_parse_json(s)
    except Exception:
        pass
    if s.startswith("```"):
        inner = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", s)
        inner = re.sub(r"\s*```$", "", inner).strip()
        if inner and inner != s:
            got = _try_json(inner)
            if got is not _MISSING:
                return got
    try:
        return json.loads(re.sub(r",(\s*[}\]])", r"\1", s))
    except Exception:
        pass
    if len(s) < 200_000:
        try:
            return ast.literal_eval(s)
        except Exception:
            pass
    return _MISSING


def _extract_json_blob(text: str) -> Optional[str]:
    """Возвращает первую сбалансированную JSON-структуру (объект или массив) из текста."""
    start = -1
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            break
    if start == -1:
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


_NAME_KEYS = ("name", "tool", "tool_name", "toolName", "function_name", "recipient", "recipient_name")
_ARG_KEYS = ("arguments", "args", "parameters", "params", "input", "tool_input", "kwargs")


def _name_args_from_dict(data: Any) -> Optional[tuple[str, Any]]:
    if not isinstance(data, dict):
        return None
    name: Optional[str] = None
    for key in _NAME_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            name = value.strip()
            break
    args: Any = _MISSING
    for key in _ARG_KEYS:
        if key in data:
            args = data[key]
            break
    nested = data.get("function")
    if isinstance(nested, dict):
        sub = _name_args_from_dict(nested)
        if sub is not None:
            name = sub[0] or name
            if sub[1] is not _MISSING or args is _MISSING:
                args = sub[1]
    if not name:
        return None
    if args is _MISSING:
        extra = {
            k: v for k, v in data.items()
            if k not in _NAME_KEYS and k not in ("type", "id", "index", "function")
        }
        args = extra if extra else {}
    return name, args


def _calls_from_json(data: Any) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if isinstance(data, list):
        for item in data:
            out.extend(_calls_from_json(item))
        return out
    if isinstance(data, dict):
        for key in ("tool_calls", "calls", "tool_call"):
            nested_data = data.get(key)
            if isinstance(nested_data, (list, dict)):
                nested = _calls_from_json(nested_data)
                if nested:
                    return nested
        item = _name_args_from_dict(data)
        if item is not None:
            out.append(item)
    return out


def _normalize_arguments(args: Any) -> str:
    """Всегда возвращает валидную JSON-строку с аргументами вызова."""
    if args is _MISSING or args is None:
        return "{}"
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return "{}"
        parsed = _try_json(s)
        if parsed is not _MISSING:
            return _normalize_arguments(parsed)
        return _dumps({"input": s})
    if isinstance(args, dict):
        return _dumps(args)
    if isinstance(args, list):
        return _dumps({"items": args})
    return _dumps({"input": args})


def _make_tool_calls(pairs: Iterable[tuple[str, Any]]) -> list[dict]:
    stamp = int(time.time() * 1000)
    calls: list[dict] = []
    for idx, (name, args) in enumerate(pairs):
        if not name:
            continue
        calls.append(
            {
                "id": f"call_{stamp}_{idx}",
                "type": "function",
                "function": {"name": str(name).strip(), "arguments": _normalize_arguments(args)},
            }
        )
    return calls


# ---------------------------------------------------------------------------
# Разбор вызовов инструментов из ответа DeepSeek Web
# ---------------------------------------------------------------------------
_ATTR_RE = re.compile(r"""([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")
_KV_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*[:=]\s*(.*)$")


def _parse_attrs(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for match in _ATTR_RE.finditer(text or ""):
        raw = match.group(2)
        if raw is None:
            raw = match.group(3) if match.group(3) is not None else match.group(4)
        out[match.group(1).lower()] = html.unescape(raw or "")
    return out


def _coerce_scalar(value: str) -> Any:
    s = value.strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if s.lower() in ("null", "none"):
        return None
    return value


def _parse_kv(text: str) -> dict[str, str]:
    """Разбирает строки вида `key: value` (многострочные значения поддерживаются)."""
    out: dict[str, str] = {}
    current: Optional[str] = None
    for raw_line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        match = _KV_RE.match(line)
        if match and not stripped.startswith(("{", "[", "}", "]", "<", "```")):
            key = match.group(1)
            value = match.group(2).strip()
            out[key] = html.unescape(value) if "&" in value else value
            current = key
        elif current is not None:
            cont = html.unescape(stripped) if "&" in stripped else stripped
            out[current] = f"{out[current]}\n{cont}" if out[current] else cont
    return out


def _inside_spans(spans: list[tuple[int, int]], pos: int) -> bool:
    return any(start <= pos < end for start, end in spans)


class _Extraction:
    def __init__(self) -> None:
        self.spans: list[tuple[int, int]] = []
        self.pairs: list[tuple[int, str, Any]] = []


def _pairs_from_kv(text: str) -> list[tuple[str, Any]]:
    kv = _parse_kv(text)
    if not kv:
        return []
    name = None
    for key in _NAME_KEYS:
        value = kv.get(key)
        if value and value.strip():
            name = value.strip()
            break
    if not name:
        return []
    raw_args: Any = _MISSING
    for key in _ARG_KEYS:
        if key in kv:
            raw_args = kv[key]
            break
    rest = {k: _coerce_scalar(v) for k, v in kv.items() if k not in _NAME_KEYS and k not in _ARG_KEYS}
    if raw_args is _MISSING or raw_args is None:
        return [(name, rest if rest else {})]
    parsed = _try_json(raw_args) if isinstance(raw_args, str) else raw_args
    if parsed is _MISSING:
        return [(name, {"input": raw_args})]
    if isinstance(parsed, dict):
        return [(name, {**rest, **parsed})]
    return [(name, parsed)]


def _pairs_from_inner(inner: str) -> list[tuple[str, Any]]:
    """Достаёт вызовы инструментов из содержимого <<<TOOL_CALL>>> / <tool_call> и т.п."""
    s = (inner or "").strip()
    if not s:
        return []
    data = _try_json(s)
    if data is not _MISSING:
        pairs = _calls_from_json(data)
        if pairs:
            return pairs
    blob = _extract_json_blob(s)
    if blob:
        data = _try_json(blob)
        if data is not _MISSING:
            pairs = _calls_from_json(data)
            if pairs:
                return pairs
    nested = _Extraction()
    _extract_dsml(s, nested)
    if not nested.pairs:
        _extract_tagged(s, nested)
    if nested.pairs:
        return [(name, args) for _, name, args in nested.pairs]
    return _pairs_from_kv(s)


# --- <<<TOOL_CALL>>> ... <<<END_TOOL_CALL>>> ---------------------------------
_OPEN_TOOL_CALL_RE = re.compile(r"<<<\s*TOOL_CALLS?\s*>>>", re.IGNORECASE)
_CLOSE_TOOL_CALL_RE = re.compile(r"<<<\s*END_TOOL_CALL\s*>>>", re.IGNORECASE)


def _extract_openai_blocks(text: str, ex: _Extraction) -> None:
    pos = 0
    while True:
        match = _OPEN_TOOL_CALL_RE.search(text, pos)
        if match is None:
            return
        close = _CLOSE_TOOL_CALL_RE.search(text, match.end())
        next_open = _OPEN_TOOL_CALL_RE.search(text, match.end())
        if close is not None and (next_open is None or close.start() < next_open.start()):
            inner_end, span_end = close.start(), close.end()
        elif next_open is not None:
            inner_end = span_end = next_open.start()
        else:
            inner_end = span_end = len(text)
        inner = text[match.end():inner_end]
        ex.spans.append((match.start(), span_end))
        for name, args in _pairs_from_inner(inner):
            ex.pairs.append((match.start(), name, args))
        pos = max(span_end, match.end())


# --- DSML: <｜DSML｜calls> и < | | DSML | | calls> ---------------------------
_DSML_PIPE = r"[|｜]"
_DSML_NS = rf"{_DSML_PIPE}\s*(?:{_DSML_PIPE}\s*)?DSML\s*{_DSML_PIPE}\s*(?:{_DSML_PIPE}\s*)?"
_DSML_OPEN = rf"<\s*{_DSML_NS}"
_DSML_CLOSE = rf"<\s*/\s*{_DSML_NS}"
_DSML_CONTAINERS = r"(?:calls|function_calls|tool_calls|tools|invokes)"

_INVOKE_OPEN_RE = re.compile(_DSML_OPEN + r"invoke\b([^>]*?)(/?)>", re.IGNORECASE | re.DOTALL)
_INVOKE_CLOSE_RE = re.compile(_DSML_CLOSE + r"invoke\s*>", re.IGNORECASE)
_PARAM_OPEN_RE = re.compile(_DSML_OPEN + r"(?:parameter|param|argument)\b([^>]*?)(/?)>", re.IGNORECASE | re.DOTALL)
_PARAM_CLOSE_RE = re.compile(_DSML_CLOSE + r"(?:parameter|param|argument)\s*>", re.IGNORECASE)
_CONTAINER_OPEN_RE = re.compile(_DSML_OPEN + _DSML_CONTAINERS + r"\s*>", re.IGNORECASE)
_CONTAINER_CLOSE_RE = re.compile(_DSML_CLOSE + _DSML_CONTAINERS + r"\s*>", re.IGNORECASE)


def _dsml_value(raw: str, attrs: dict[str, str]) -> Any:
    value = html.unescape(raw or "")
    is_string = str(attrs.get("string", "true")).strip().lower() not in ("false", "0", "no")
    if is_string:
        return value
    stripped = value.strip()
    parsed = _try_json(stripped)
    if parsed is not _MISSING:
        return parsed
    return _coerce_scalar(stripped)


def _parse_dsml_params(inner: str) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if not inner or not inner.strip():
        return args
    matches = list(_PARAM_OPEN_RE.finditer(inner))
    if not matches:
        data = _try_json(inner)
        if isinstance(data, dict):
            return data
        blob = _extract_json_blob(inner)
        if blob:
            data = _try_json(blob)
            if isinstance(data, dict):
                return data
        kv = _parse_kv(inner)
        return {k: _coerce_scalar(v) for k, v in kv.items()}
    for idx, match in enumerate(matches):
        attrs = _parse_attrs(match.group(1) or "")
        name = attrs.get("name") or attrs.get("key") or attrs.get("param")
        if not name:
            continue
        self_closing = bool(match.group(2))
        close = _PARAM_CLOSE_RE.search(inner, match.end())
        nxt = matches[idx + 1] if idx + 1 < len(matches) else None
        if self_closing:
            raw_value = ""
        elif close is not None and (nxt is None or close.start() < nxt.start()):
            raw_value = inner[match.end():close.start()]
        elif nxt is not None:
            raw_value = inner[match.end():nxt.start()]
        else:
            raw_value = inner[match.end():]
        args[name] = _dsml_value(raw_value, attrs)
    return args


def _extract_dsml(text: str, ex: _Extraction) -> None:
    invoke_matches = [m for m in _INVOKE_OPEN_RE.finditer(text) if not _inside_spans(ex.spans, m.start())]
    if not invoke_matches:
        return
    invoke_spans: list[tuple[int, int]] = []
    for idx, match in enumerate(invoke_matches):
        attrs = _parse_attrs(match.group(1) or "")
        self_closing = bool(match.group(2))
        name = attrs.get("name") or attrs.get("tool") or attrs.get("tool_name") or attrs.get("function")
        close = _INVOKE_CLOSE_RE.search(text, match.end())
        nxt = invoke_matches[idx + 1] if idx + 1 < len(invoke_matches) else None
        if close is not None and (nxt is None or close.start() < nxt.start()):
            inner_end, span_end = close.start(), close.end()
        elif nxt is not None:
            inner_end = span_end = nxt.start()
        else:
            inner_end = span_end = len(text)
        inner = "" if self_closing else text[match.end():inner_end]
        if name:
            ex.pairs.append((match.start(), name.strip(), _parse_dsml_params(inner)))
        invoke_spans.append((match.start(), span_end))
    containers = list(_CONTAINER_OPEN_RE.finditer(text))
    for idx, cmatch in enumerate(containers):
        if _inside_spans(ex.spans, cmatch.start()):
            continue
        close = _CONTAINER_CLOSE_RE.search(text, cmatch.end())
        next_container = containers[idx + 1] if idx + 1 < len(containers) else None
        if close is not None and (next_container is None or close.start() < next_container.start()):
            end = close.end()
        else:
            limit = next_container.start() if next_container is not None else len(text)
            inner_ends = [e for s, e in invoke_spans if cmatch.end() <= s < limit]
            end = max(inner_ends) if inner_ends else cmatch.end()
        ex.spans.append((cmatch.start(), end))
    ex.spans.extend(invoke_spans)


# --- <ds_tool_call>, <tool_call>, <function_call> и XML-теги ----------------
_PAYLOAD_TAGS = ("ds_tool_call", "tool_call", "tool_calls", "function_call", "function_calls")
_XML_TOOL_TAGS: dict[str, str] = {
    "run_command": "command",
    "read_file": "path",
    "list_dir": "path",
    "write_file": "path",
    "search_files": "query",
    "grep": "pattern",
}


def _pairs_from_tag_inner(
    tag: str, inner: str, payload: bool, default_key: Optional[str]
) -> list[tuple[str, Any]]:
    if payload:
        return _pairs_from_inner(inner)
    s = (inner or "").strip()
    if not s:
        return []
    data = _try_json(s)
    if isinstance(data, dict) and data:
        return [(tag, data)]
    kv = _parse_kv(inner)
    if kv:
        return [(tag, {k: _coerce_scalar(v) for k, v in kv.items()})]
    return [(tag, {default_key or "input": _coerce_scalar(html.unescape(s))})]


def _extract_tag_block(
    text: str,
    ex: _Extraction,
    tag: str,
    payload: bool,
    default_key: Optional[str] = None,
) -> None:
    open_re = re.compile(rf"<\s*{tag}\b([^>]*)>", re.IGNORECASE)
    close_re = re.compile(rf"<\s*/\s*{tag}\s*>", re.IGNORECASE)
    matches = list(open_re.finditer(text))
    consumed_until = -1
    for idx, match in enumerate(matches):
        if match.start() < consumed_until or _inside_spans(ex.spans, match.start()):
            continue
        close = close_re.search(text, match.end())
        nxt = matches[idx + 1] if idx + 1 < len(matches) else None
        if close is not None and (nxt is None or close.start() < nxt.start()):
            inner_end, span_end = close.start(), close.end()
        elif nxt is not None:
            inner_end = span_end = nxt.start()
        else:
            inner_end = span_end = len(text)
        inner = text[match.end():inner_end]
        ex.spans.append((match.start(), span_end))
        consumed_until = span_end
        attrs = _parse_attrs(match.group(1) or "")
        pairs = _pairs_from_tag_inner(tag, inner, payload, default_key)
        if payload and not pairs:
            name = attrs.get("name") or attrs.get("tool")
            if name:
                pairs = [(name.strip(), {k: v for k, v in attrs.items() if k != "name"})]
        for name, args in pairs:
            ex.pairs.append((match.start(), name, args))


def _extract_tagged(text: str, ex: _Extraction) -> None:
    for tag in _PAYLOAD_TAGS:
        _extract_tag_block(text, ex, tag, payload=True)
    for tag, default_key in _XML_TOOL_TAGS.items():
        _extract_tag_block(text, ex, tag, payload=False, default_key=default_key)


def _merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted((s, e) for s, e in spans if e > s):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _cut_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    parts: list[str] = []
    pos = 0
    for start, end in spans:
        if start > pos:
            parts.append(text[pos:start])
        pos = max(pos, end)
    if pos < len(text):
        parts.append(text[pos:])
    return "".join(parts)


def _tidy_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"```[A-Za-z0-9_-]*\s*```", "", text)      # пустые ограждения после вырезания блока
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Вырезает блоки вызовов инструментов из ответа и возвращает (очищенный текст, tool_calls)."""
    if not text:
        return "", []
    ex = _Extraction()
    _extract_openai_blocks(text, ex)
    _extract_dsml(text, ex)
    _extract_tagged(text, ex)
    if not ex.spans and not ex.pairs:
        return text.strip(), []
    spans = _merge_spans(ex.spans)
    clean = _tidy_text(_cut_spans(text, spans))
    ex.pairs.sort(key=lambda item: item[0])
    calls = _make_tool_calls([(name, args) for _, name, args in ex.pairs])
    return clean, calls


# ---------------------------------------------------------------------------
# Сборка промпта: сообщения + инструменты
# ---------------------------------------------------------------------------
MAX_TOOL_SCHEMA_CHARS = 1600
MAX_TOOL_DESCRIPTION_CHARS = 400
MAX_TOOLS_BLOCK_CHARS = 14000

_TOOLS_HEADER = """[TOOL CALLING]
You can call tools. To call a tool you MUST output exactly this block:
<<<TOOL_CALL>>>{"name":"tool_name","arguments":{...}}<<<END_TOOL_CALL>>>
Rules:
- one JSON object per block, keys: "name" and "arguments" (arguments is a JSON object);
- several calls -> output several blocks one after another;
- no markdown fences and no prose inside a block;
- after a tool-call block stop: the tool result arrives in the next message;
- never invent tool results; if no tool is needed, answer normally."""


def _shorten(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def build_tools_instruction(tools: Any, tool_choice: Any = "auto") -> str:
    """Компактная инструкция по вызову инструментов для глубокого веб-чата."""
    choice = tool_choice
    forced_name: Optional[str] = None
    if isinstance(choice, dict):
        fn = choice.get("function") if isinstance(choice.get("function"), dict) else choice
        forced_name = str(fn.get("name") or "").strip() or None
        choice = "required" if forced_name else "auto"
    choice = str(choice or "auto").lower()

    if choice == "none":
        if not tools:
            return ""
        return ("[TOOL CALLING]\nTool calling is disabled for this reply: output NO tool-call blocks "
                "and NO tool markup. Answer with plain text only.")

    tool_defs: list[tuple[str, str, Any]] = []
    for item in tools or []:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = str(fn.get("name") or item.get("name") or "").strip()
        if not name:
            continue
        description = _shorten(fn.get("description") or item.get("description") or "", MAX_TOOL_DESCRIPTION_CHARS)
        parameters = fn.get("parameters") or fn.get("input_schema") or item.get("parameters") or {}
        tool_defs.append((name, description, parameters))
    if not tool_defs:
        return ""

    lines = [_TOOLS_HEADER]
    if forced_name:
        lines.append(f'You MUST call the tool "{forced_name}" exactly once in this reply.')
    elif choice in ("required", "any"):
        lines.append("You MUST call at least one tool in this reply.")
    lines.append("Available tools:")
    used = 0
    for index, (name, description, parameters) in enumerate(tool_defs, start=1):
        try:
            schema = _dumps(parameters)
        except Exception:
            schema = "{}"
        if len(schema) > MAX_TOOL_SCHEMA_CHARS:
            schema = schema[:MAX_TOOL_SCHEMA_CHARS] + "…(truncated)"
        entry = f"{index}) {name}" + (f" — {description}" if description else "") + f"\n   parameters: {schema}"
        if used + len(entry) > MAX_TOOLS_BLOCK_CHARS:
            lines.append(f"(+{len(tool_defs) - index + 1} more tools omitted due to size)")
            break
        lines.append(entry)
        used += len(entry)
    return "\n".join(lines)


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = str(part.get("type") or "text")
                if ptype in ("text", "input_text", "output_text"):
                    parts.append(str(part.get("text") or ""))
                elif ptype in ("image_url", "image", "input_image"):
                    parts.append("[image]")
                elif "text" in part:
                    parts.append(str(part.get("text") or ""))
                else:
                    parts.append(json.dumps(part, ensure_ascii=False))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _serialize_tool_call(call: Any) -> Optional[str]:
    if not isinstance(call, dict):
        return None
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = str(fn.get("name") or call.get("name") or "").strip()
    if not name:
        return None
    args = fn.get("arguments", call.get("arguments", {}))
    if isinstance(args, str):
        parsed = _try_json(args)
        args = parsed if parsed is not _MISSING else {"input": args}
    if not isinstance(args, dict):
        args = {"input": args}
    return TOOL_CALL_OPEN + _dumps({"name": name, "arguments": args}) + TOOL_CALL_CLOSE


def _computer_use_instruction() -> str:
    """Короткая инструкция для модели, как дёргать локальный computer_use.py через bash."""
    if not COMPUTER_USE:
        return ""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(base_dir, "computer_use.py")
    if not os.path.exists(script):
        return ""
    venv_python = os.path.join(
        base_dir, ".venv", "Scripts", "python.exe" if os.name == "nt" else "python"
    ) if os.name == "nt" else os.path.join(base_dir, ".venv", "bin", "python")
    python = venv_python if os.path.exists(venv_python) else "python"
    if os.name == "nt":
        prefix = f"$env:COMPUTER_USE_ALLOW='1'; & \"{python}\" \"{script}\""
    else:
        prefix = f"COMPUTER_USE_ALLOW=1 \"{python}\" \"{script}\""
    return (
        "[COMPUTER USE]\n"
        "Если пользователь явно просит управлять мышью, клавиатурой или экраном, "
        f"используй bash-инструмент и команду: {prefix} <действие> ...\n"
        "Действия: size | position | move X Y | click X Y [--button left|right|middle] [--clicks 1|2] | "
        "scroll X Y AMOUNT | type \"текст\" | hotkey ctrl+c | press enter | wait SECONDS | screenshot [PATH].\n"
        "screenshot только сохраняет PNG (модель картинку через этот чат не видит). "
        "Кликай только по координатам от пользователя или известным из HTML/логов; "
        "деструктивные действия (удаление, отправка, оплата) без подтверждения не делай."
    )


def messages_to_prompt(messages: Any, tools: Any = None, tool_choice: Any = "auto") -> str:
    """Собирает единый промпт для веб-чата из messages (с tools и role="tool")."""
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    if not msgs:
        return ""
    tools_block = build_tools_instruction(tools, tool_choice)

    if len(msgs) == 1 and not tools_block:
        only = msgs[0]
        if str(only.get("role") or "user").lower() in ("user", "system", "developer") and isinstance(
            only.get("content"), str
        ):
            return only["content"]

    system_parts: list[str] = []
    for message in msgs:
        if str(message.get("role") or "user").lower() in ("system", "developer"):
            text = _content_to_text(message.get("content")).strip()
            if text:
                system_parts.append(text)

    sections: list[str] = []
    if tools_block:
        sections.append(tools_block)
    if system_parts:
        sections.append("[SYSTEM]\n" + "\n\n".join(system_parts))
    if tools_block:
        computer_block = _computer_use_instruction()
        if computer_block:
            sections.append(computer_block)

    for message in msgs:
        role = str(message.get("role") or "user").lower()
        if role in ("system", "developer"):
            continue
        text = _content_to_text(message.get("content")).strip()
        if role in ("tool", "function"):
            header = "[TOOL RESULT"
            name = str(message.get("name") or "").strip()
            call_id = str(message.get("tool_call_id") or message.get("id") or "").strip()
            if name:
                header += f" name={name}"
            if call_id:
                header += f" id={call_id}"
            header += "]"
            sections.append(f"{header}\n{text}" if text else header)
        elif role == "assistant":
            blocks: list[str] = []
            if text:
                blocks.append(text)
            raw_calls = message.get("tool_calls")
            if isinstance(raw_calls, list):
                for call in raw_calls:
                    serialized = _serialize_tool_call(call)
                    if serialized:
                        blocks.append(serialized)
            legacy = message.get("function_call")
            if isinstance(legacy, dict):
                serialized = _serialize_tool_call(legacy)
                if serialized:
                    blocks.append(serialized)
            if blocks:
                sections.append("[ASSISTANT]\n" + "\n".join(blocks))
        else:
            if text:
                sections.append(f"[USER]\n{text}")

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Дельта-отправка: не дублируем историю и схемы инструментов на каждом шаге
# ---------------------------------------------------------------------------
def _reset_conversation() -> None:
    """Сбрасывает состояние «прогретого» чата (новый чат / перезапуск окна / ошибка отправки)."""
    global _PRIMED_COUNT, _PRIMED_URL
    _PRIMED_COUNT = 0
    _PRIMED_URL = ""


def _sync_primed_with_page() -> None:
    """Сбрасывает дельту, если живой чат сменил URL (ручной переход в новый чат, логин-редирект и т.п.)."""
    if not _PRIMED_COUNT or not _PRIMED_URL or _PAGE is None:
        return
    try:
        current_url = _PAGE.url
    except Exception:
        return
    if current_url and current_url != _PRIMED_URL:
        _reset_conversation()


def _new_messages_for_window(messages: list, primed: int) -> list:
    """Возвращает только новые сообщения, которых ещё нет в живом окне.

    Assistant-сообщения исключаются: они являются зеркалом того, что DeepSeek уже
    сгенерировал в окне, и повторная отправка создала бы дубликат в одном чате.
    """
    delta = messages[primed:] if 0 <= primed < len(messages) else list(messages)
    keep: list = []
    for m in delta:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").lower()
        if role in ("user", "tool", "function"):
            keep.append(m)
    return keep


_DELTA_REMINDER = (
    "Продолжай работу. Если нужно вызвать инструмент — используй тот же формат "
    "<<<TOOL_CALL>>>{\"name\":\"…\",\"arguments\":{…}}<<<END_TOOL_CALL>>> из инструкции выше."
)


def _prepare_window_prompt(
    messages: Any, tools: Any, tool_choice: Any
) -> tuple[str, bool]:
    """Готовит промпт для отправки в окно DeepSeek.

    Возвращает ``(prompt, is_full_prime)``. При ``DELTA_SEND`` на первом сообщении
    (или после ``/new-chat``) отправляется весь контекст, а на следующих шагах —
    только новые сообщения ``role="tool"`` / новая реплика ``user`` (без схем
    инструментов и истории). Обновляет счётчик отправленных сообщений ``_PRIMED_COUNT``.
    """
    global _PRIMED_COUNT
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    n = len(msgs)
    if not DELTA_SEND or _PRIMED_COUNT == 0 or n <= _PRIMED_COUNT:
        prompt = messages_to_prompt(msgs, tools=tools, tool_choice=tool_choice)
        _PRIMED_COUNT = n
        return prompt, True
    new = _new_messages_for_window(msgs, _PRIMED_COUNT)
    if not new:
        # Ничего нового для окна (только assistant-эхо) — перестраховываемся полной отправкой.
        prompt = messages_to_prompt(msgs, tools=tools, tool_choice=tool_choice)
        _PRIMED_COUNT = n
        return prompt, True
    prompt = messages_to_prompt(new, tools=None, tool_choice="auto")
    if DELTA_TOOLS_REMINDER:
        prompt = (prompt + "\n\n" + _DELTA_REMINDER) if prompt.strip() else _DELTA_REMINDER
    _PRIMED_COUNT = n
    return prompt, False


def _log_tool_results(messages: Any, since: int = 0) -> int:
    """Печатает краткую сводку входящих ``role="tool"`` (имя/id + ~80 симв. результата).

    Возвращает количество залогированных результатов. ``since`` ограничивает вывод
    только новыми сообщениями (для дельта-шага логируются только реально отправляемые).
    """
    count = 0
    for idx, m in enumerate(messages or []):
        if idx < since:
            continue
        if not isinstance(m, dict):
            continue
        if str(m.get("role") or "").lower() not in ("tool", "function"):
            continue
        count += 1
        name = str(m.get("name") or "").strip()
        call_id = str(m.get("tool_call_id") or m.get("id") or "").strip()
        text = _content_to_text(m.get("content")).replace("\n", " ")
        preview = (text[:80] + "…") if len(text) > 80 else text
        label = f"{name}" + (f" id={call_id}" if call_id else "")
        _log(f"↳ TOOL RESULT {label}: {preview}")
    return count


# ---------------------------------------------------------------------------
# Браузер (Playwright) и работа с DOM chat.deepseek.com
# ---------------------------------------------------------------------------
_READ_ANSWER_JS = r"""
(arg) => {
  const opts = (arg && typeof arg === 'object') ? arg : {count: arg || 0};
  const count = Number(opts.count || 0);
  const provider = String(opts.provider || 'deepseek').toLowerCase();
  const collectRoots = () => {
    if (provider === 'qwen') {
      const responses = Array.from(document.querySelectorAll('.chat-response-message'));
      const pickMarkdown = (root) => {
        const all = Array.from(root.querySelectorAll('.qwen-markdown'));
        if (!all.length) return root;
        const visible = all.filter(
          (el) => !el.closest('[class*="thinking"], [class*="reasoning"], [class*="think"]')
        );
        return visible.length ? visible[visible.length - 1] : all[all.length - 1];
      };
      if (responses.length) return responses.map(pickMarkdown);
      return Array.from(document.querySelectorAll('.qwen-markdown'));
    }
    const dsBlocks = Array.from(document.querySelectorAll('.ds-markdown'));
    if (dsBlocks.length) return dsBlocks;
    return Array.from(document.querySelectorAll('.qwen-markdown'));
  };
  const blocks = collectRoots();
  if (!blocks.length) return '';
  if (count > 0 && blocks.length <= count) return '';
  const root = blocks[blocks.length - 1];
  const BLOCK_TAGS = new Set(['DIV','P','LI','UL','OL','PRE','TR','TABLE','H1','H2','H3','H4','H5','H6',
                              'SECTION','ARTICLE','BLOCKQUOTE','HR']);
  let out = '';
  let pendingListPrefix = '';
  const walk = (node) => {
    if (node.nodeType === 3) {
      const txt = node.nodeValue || '';
      if (pendingListPrefix && txt.trim()) { out += pendingListPrefix; pendingListPrefix = ''; }
      out += txt;
      return;
    }
    if (node.nodeType !== 1) return;
    const el = node;
    if (el.classList && (el.classList.contains('ds-think-content') ||
                         el.classList.contains('ds-markdown-thinking'))) return;
    if (el.getAttribute && el.getAttribute('aria-hidden') === 'true') return;
    const className = (typeof el.className === 'string' ? el.className : '').toLowerCase();
    if (className.includes('think') || className.includes('reasoning')) return;
    const tag = (el.tagName || '').toUpperCase();
    if (tag === 'BUTTON' || tag === 'SCRIPT' || tag === 'STYLE' || tag === 'SVG') return;
    if (tag === 'BR') { out += '\n'; return; }
    const parentTag = ((el.parentElement && el.parentElement.tagName) || '').toUpperCase();
    const isListItem = tag === 'LI' || className.includes('list-item');
    let display = '';
    try { display = getComputedStyle(el).display || ''; } catch (e) { display = ''; }
    const isBlock = BLOCK_TAGS.has(tag) || isListItem ||
      ['block', 'list-item', 'flex', 'grid'].includes(display) ||
      className.includes('paragraph') || className.includes('heading');
    if (isListItem) {
      let marker = '- ';
      if (tag === 'LI' && parentTag === 'OL') {
        let idx = 1;
        let sib = el.previousSibling;
        while (sib) {
          if (sib.nodeType === 1 && (sib.tagName || '').toUpperCase() === 'LI') idx++;
          sib = sib.previousSibling;
        }
        marker = idx + '. ';
      }
      pendingListPrefix = marker;
    }
    if (isBlock && out && !out.endsWith('\n')) out += '\n';
    for (const child of el.childNodes) walk(child);
    if (isListItem) pendingListPrefix = '';
    if (isBlock && out && !out.endsWith('\n')) out += '\n';
  };
  walk(root);
  return out;
}
"""


_COUNT_ANSWERS_JS = r"""
(opts) => {
  const provider = String((opts && opts.provider) || 'deepseek').toLowerCase();
  if (provider === 'qwen') {
    const responses = document.querySelectorAll('.chat-response-message').length;
    return responses || document.querySelectorAll('.qwen-markdown').length;
  }
  return document.querySelectorAll('.ds-markdown').length ||
         document.querySelectorAll('.qwen-markdown').length;
}
"""


_LOGIN_BUTTON_JS = r"""
() => {
  const wanted = new Set(['войти', 'log in', 'login', 'sign in']);
  const els = Array.from(document.querySelectorAll('button, a, [role="button"]'));
  return els.some((el) => wanted.has((el.innerText || el.textContent || '').trim().toLowerCase()));
}
"""


_ACCESS_VERIFICATION_JS = r"""
() => {
  const text = ((document.body && document.body.innerText) || '').toLowerCase();
  return text.includes('access verification') ||
         text.includes('verify that you are a real person');
}
"""


def _input_selectors() -> tuple[str, ...]:
    selectors: list[str] = []
    for selector in (INPUT_SELECTOR, "textarea"):
        if selector and selector not in selectors:
            selectors.append(selector)
    return tuple(selectors)


async def _fill_input(page, prompt: str) -> None:
    last_exc: Exception | None = None
    for selector in _input_selectors():
        try:
            await page.fill(selector, prompt)
            return
        except Exception as exc:  # пробуем следующий селектор (например, общий textarea)
            last_exc = exc
    if last_exc is not None:
        raise last_exc


async def _login_button_visible(page) -> bool:
    """Видна ли кнопка входа (для Qwen гостевой ввод может не отправляться)."""
    if PROVIDER != "qwen":
        return False
    try:
        return bool(await page.evaluate(_LOGIN_BUTTON_JS))
    except Exception:
        return False


async def _access_verification_visible(page) -> bool:
    """Видна ли проверка Access Verification (Qwen/антибот)."""
    try:
        return bool(await page.evaluate(_ACCESS_VERIFICATION_JS))
    except Exception:
        return False


async def _submit_prompt(page) -> None:
    """Отправляет заполненный промпт.

    DeepSeek отправляется по Enter, а у Qwen Enter в textarea сообщение не шлёт —
    там нужно кликнуть кнопку ``button.send-button`` (появляется после ввода текста).
    """
    for _attempt in range(10):
        for selector in SEND_BUTTON_SELECTORS:
            try:
                locator = page.locator(selector)
                if await locator.count() > 0:
                    await locator.first.click(timeout=3000)
                    return
            except Exception:
                continue
        if not SEND_BUTTON_SELECTORS:
            break
        await asyncio.sleep(0.2)
    await page.keyboard.press("Enter")


async def _log_auth_state(page) -> bool:
    authorized = False
    for selector in _input_selectors():
        try:
            if await page.locator(selector).count() > 0:
                authorized = True
                break
        except Exception:
            continue
    if await _access_verification_visible(page):
        _log(
            f"⚠️ {PROVIDER_LABEL} показывает Access Verification. Заверши проверку вручную в окне; "
            "если тело проверки пустое/не отображается — перезапусти и выбери браузер "
            "«2) Мой обычный Chrome (CDP)», там вход и проверка работают как в обычном браузере"
        )
        return False
    if authorized and await _login_button_visible(page):
        _log(
            f"⚠️ В окне {PROVIDER_LABEL} видна кнопка входа: сначала войди в аккаунт — "
            "без входа запрос может отклоняться («нет разрешения на доступ»)"
        )
        return False
    if authorized:
        _log(f"✅ Поле ввода {PROVIDER_LABEL} найдено — можно отправлять запросы")
    else:
        _log(f"ℹ️ Поле ввода не найдено: войди в аккаунт {PROVIDER_LABEL} в открывшемся окне Chromium")
    return authorized


async def _ensure_page():
    global _PLAYWRIGHT, _BROWSER, _CONTEXT, _PAGE
    if _PAGE is not None and not _PAGE.is_closed():
        return _PAGE
    try:
        from playwright.async_api import async_playwright
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise DeepSeekUIError(
            "Playwright не установлен. Запусти install.sh / install.ps1 "
            "или `pip install -r requirements.txt && playwright install chromium`."
        ) from exc
    if _PLAYWRIGHT is None:
        _PLAYWRIGHT = await async_playwright().start()

    using_cdp = bool(CDP_URL)
    if using_cdp:
        # Подключаемся к уже открытому браузеру пользователя (минуем капчу/WAF Playwright).
        try:
            _log(f"Подключаюсь к браузеру через CDP: {CDP_URL}")
            _BROWSER = await _PLAYWRIGHT.chromium.connect_over_cdp(CDP_URL)
            _reset_conversation()
            if _BROWSER.contexts:
                _CONTEXT = _BROWSER.contexts[0]
            else:
                _CONTEXT = await _BROWSER.new_context()
            _PAGE = _CONTEXT.pages[0] if _CONTEXT.pages else await _CONTEXT.new_page()
            _log("✅ Подключено через CDP к уже открытому браузеру пользователя")
        except Exception as exc:
            _log(f"⚠️ Не удалось подключиться через CDP ({exc}); откатываюсь на локальный Chromium")
            using_cdp = False
            _BROWSER = None

    if not using_cdp:
        if _CONTEXT is not None:
            # Окно могли закрыть вручную — освобождаем профиль перед повторным запуском.
            try:
                await _CONTEXT.close()
            except Exception:
                pass
        _reset_conversation()
        _log(f"Открываю Chromium (headless={HEADLESS}), профиль: {PROFILE_DIR}")
        try:
            try:
                _CONTEXT = await _PLAYWRIGHT.chromium.launch_persistent_context(
                    user_data_dir=PROFILE_DIR,
                    channel="chrome",
                    headless=HEADLESS,
                    viewport={"width": 1280, "height": 860},
                    args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
                )
            except Exception:
                _CONTEXT = await _PLAYWRIGHT.chromium.launch_persistent_context(
                    user_data_dir=PROFILE_DIR,
                    headless=HEADLESS,
                    viewport={"width": 1280, "height": 860},
                    args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
                )
        except Exception as exc:
            raise DeepSeekUIError(
                "Не удалось открыть Chromium. Закрой все окна прошлого запуска "
                f"и повтори попытку. Детали: {exc}"
            ) from exc
        _PAGE = _CONTEXT.pages[0] if _CONTEXT.pages else await _CONTEXT.new_page()

    try:
        await _PAGE.goto(CHAT_URL, wait_until="domcontentloaded", timeout=60000)
    except Exception as exc:
        raise DeepSeekUIError(f"Не удалось открыть {CHAT_URL}: {exc}") from exc
    await asyncio.sleep(1.5)
    await _log_auth_state(_PAGE)
    return _PAGE


async def _wait_for_input(page, timeout_ms: int = 20000) -> None:
    for selector in _input_selectors():
        try:
            if await page.locator(selector).count() > 0:
                return
        except Exception:
            continue
    try:
        await page.wait_for_selector("textarea", timeout=timeout_ms)
    except Exception as exc:
        if await _access_verification_visible(page):
            raise DeepSeekUIError(
                "Появилась проверка Access Verification. Заверши её вручную в окне браузера "
                "(при необходимости войди в аккаунт) и повтори запрос. Если тело проверки "
                "не отображается (пустой белый прямоугольник) — перезапусти и при выборе браузера "
                "укажи «2) Мой обычный Chrome (CDP)»: там проверка и вход работают как в обычном браузере."
            ) from exc
        raise DeepSeekUIError(
            f"На {CHAT_URL} не найдено поле ввода ({', '.join(_input_selectors())}). "
            f"Скорее всего, сессия истекла или нужна авторизация: войди в аккаунт {PROVIDER_LABEL} "
            "в окне Chromium и повтори запрос."
        ) from exc


async def _ensure_ready() -> None:
    """Проверяет, что окно веб-чата открыто и готово принимать текст."""
    async with _LOCK:
        page = await _ensure_page()
        await _wait_for_input(page)


async def _collect_via_live_page(
    prompt: str, on_snapshot: Optional[Callable[[str], None]] = None
) -> str:
    """Отправляет промпт в открытое окно веб-чата и возвращает сырой текст ответа.

    on_snapshot вызывается на каждый новый снапшот текста ответа (без блока размышлений).
    Пока функция работает, запросы следующих клиентов ждут на _LOCK.
    """
    global _PRIMED_URL
    async with _LOCK:
        page = await _ensure_page()
        await _wait_for_input(page)
        try:
            prev_count = int(await page.evaluate(_COUNT_ANSWERS_JS, {"provider": PROVIDER}) or 0)
        except Exception as exc:
            raise DeepSeekUIError(f"Не удалось прочитать DOM {PROVIDER_LABEL}: {exc}") from exc
        if await _login_button_visible(page):
            raise DeepSeekUIError(
                f"{PROVIDER_LABEL} требует вход: в открывшемся окне Chromium нажми «Войти», "
                "авторизуйся и повтори запрос. Без входа отправка может отклоняться "
                "ошибкой «нет разрешения на доступ»."
            )
        try:
            await _fill_input(page, prompt)
            await _submit_prompt(page)
        except DeepSeekUIError:
            raise
        except Exception as exc:
            raise DeepSeekUIError(f"Не удалось отправить сообщение в {PROVIDER_LABEL}: {exc}") from exc

        started = time.time()
        last_text = ""
        last_change = started
        while True:
            if page.is_closed():
                raise DeepSeekUIError(
                    f"Окно браузера закрыто. Перезапусти app.py, войди в аккаунт {PROVIDER_LABEL} и повтори запрос."
                )
            now = time.time()
            if now - started > REQUEST_TIMEOUT:
                raise DeepSeekUIError(
                    f"Таймаут ожидания ответа {PROVIDER_LABEL} ({REQUEST_TIMEOUT:.0f} c). Попробуй ещё раз или сократи промпт."
                )
            await asyncio.sleep(POLL_INTERVAL)
            try:
                raw = await page.evaluate(
                    _READ_ANSWER_JS, {"count": prev_count, "provider": PROVIDER}
                )
            except Exception as exc:
                if page.is_closed():
                    raise DeepSeekUIError(
                        "Окно браузера закрыто во время ожидания ответа. Перезапусти app.py."
                    ) from exc
                raise DeepSeekUIError(f"Ошибка чтения DOM DeepSeek: {exc}") from exc
            raw = (raw or "").replace("\xa0", " ")
            if raw and raw != last_text:
                if not last_text:
                    _log(f"← Появился текст ответа ({len(raw)} симв.)")
                last_text = raw
                last_change = time.time()
                if on_snapshot is not None:
                    try:
                        on_snapshot(raw)
                    except Exception:
                        _log("⚠️ Ошибка в обработчике снапшота (пропущено)")
                continue
            if last_text and (time.time() - last_change) >= STABLE_SECONDS:
                break
            if not last_text and (time.time() - last_change) >= FIRST_TOKEN_TIMEOUT:
                raise DeepSeekUIError(
                    f"{PROVIDER_LABEL} не начал отвечать. Проверь окно Chromium (авторизация, лимиты, ошибка на странице)."
                )
        try:
            _PRIMED_URL = page.url
        except Exception:
            pass
        _log(f"✔ Ответ {PROVIDER_LABEL} получен: {len(last_text)} симв.")
        return last_text


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _log(f"{PROVIDER_LABEL} Local OpenAI API v{VERSION} запускается...")
    try:
        async with _LOCK:
            await _ensure_page()
    except Exception as exc:
        _log(f"⚠️ Не удалось сразу открыть окно {PROVIDER_LABEL}: {exc}")
    yield


app = FastAPI(title=f"{PROVIDER_LABEL} Local OpenAI API", version=VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_auth(request: Request) -> None:
    if not API_KEY:
        return
    auth = request.headers.get("authorization", "")
    if auth != f"Bearer {API_KEY}":
        _log(f"✖ 401 Unauthorized ({request.method} {request.url.path})")
        raise HTTPException(status_code=401, detail="Invalid API key")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _usage(prompt: str, completion: str) -> dict:
    prompt_tokens = _estimate_tokens(prompt)
    completion_tokens = _estimate_tokens(completion) if completion else 0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _chunk(cid: str, created: int, model: str, delta: dict, finish_reason: Optional[str] = None) -> dict:
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _sse(payload: Any) -> str:
    if isinstance(payload, str):
        return f"data: {payload}\n\n"
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


async def _sse_completion(
    model: str, prompt: str, cid: str, created: int, include_usage: bool
) -> AsyncIterator[str]:
    """Генератор SSE-чанков: текст по мере появления, затем tool_calls или finish_reason."""
    queue: asyncio.Queue = asyncio.Queue()
    guard = StreamGuard()

    def on_snapshot(raw: str) -> None:
        queue.put_nowait(("snap", raw))

    async def runner() -> None:
        try:
            raw = await _collect_via_live_page(prompt, on_snapshot=on_snapshot)
            queue.put_nowait(("done", raw))
        except DeepSeekUIError as exc:
            _reset_conversation()
            queue.put_nowait(("error", str(exc)))
        except Exception as exc:  # pragma: no cover
            _reset_conversation()
            queue.put_nowait(("error", f"Ошибка {PROVIDER_LABEL}/Playwright: {exc}"))

    task = asyncio.create_task(runner())
    yield _sse(_chunk(cid, created, model, {"role": "assistant", "content": ""}))

    emitted_any = False
    raw_final = ""
    error_text: Optional[str] = None
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "snap":
                delta = guard.feed(payload)
                if delta:
                    emitted_any = True
                    yield _sse(_chunk(cid, created, model, {"content": delta}))
            elif kind == "done":
                raw_final = payload
                break
            else:
                error_text = payload
                break
    finally:
        if not task.done():
            # Не отменяем задачу: браузер должен довести генерацию до конца,
            # иначе следующий запрос попадёт в «занятое» окно.
            task.add_done_callback(lambda t: t.cancelled() or t.exception())

    if error_text is not None:
        _log(f"✖ Ошибка стриминга: {error_text}")
        yield _sse({"error": {"message": error_text, "type": "deepseek_error"}})
        yield _sse("[DONE]")
        return

    clean, calls = parse_tool_calls(raw_final)
    if not emitted_any and clean:
        yield _sse(_chunk(cid, created, model, {"content": clean}))

    if calls:
        for idx, call in enumerate(calls):
            fn = call["function"]
            yield _sse(
                _chunk(
                    cid,
                    created,
                    model,
                    {
                        "tool_calls": [
                            {
                                "index": idx,
                                "id": call["id"],
                                "type": "function",
                                "function": {"name": fn["name"], "arguments": ""},
                            }
                        ]
                    },
                )
            )
            if fn["arguments"]:
                yield _sse(
                    _chunk(
                        cid,
                        created,
                        model,
                        {"tool_calls": [{"index": idx, "function": {"arguments": fn["arguments"]}}]},
                    )
                )
        _log("🔧 SSE tool_calls: " + ", ".join(c["function"]["name"] for c in calls))

    yield _sse(_chunk(cid, created, model, {}, "tool_calls" if calls else "stop"))
    if include_usage:
        yield _sse(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": _usage(prompt, raw_final),
            }
        )
    yield _sse("[DONE]")


@app.get("/health")
async def health():
    try:
        browser_open = _PAGE is not None and not _PAGE.is_closed()
    except Exception:
        browser_open = False
    return {
        "ok": True,
        "version": VERSION,
        "provider": PROVIDER,
        "chat_url": CHAT_URL,
        "model": DEFAULT_MODEL,
        "browser_open": browser_open,
        "busy": _LOCK.locked(),
        "requests": _REQUEST_COUNT,
        "tool_calling": True,
        "streaming": True,
    }


@app.get("/v1/models")
@app.get("/models")
async def list_models(request: Request):
    _check_auth(request)
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": 1700000000, "owned_by": "local"}
            for name in MODEL_ALIASES
        ],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    global _REQUEST_COUNT
    _check_auth(request)
    _REQUEST_COUNT += 1
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            {"error": {"message": "Тело запроса не является валидным JSON", "type": "invalid_request_error"}},
            status_code=400,
        )
    if not isinstance(body, dict):
        return JSONResponse(
            {"error": {"message": "Ожидался JSON-объект", "type": "invalid_request_error"}}, status_code=400
        )

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return JSONResponse(
            {"error": {"message": "Empty messages", "type": "invalid_request_error"}}, status_code=400
        )

    model = str(body.get("model") or DEFAULT_MODEL)
    stream = bool(body.get("stream"))
    tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    tool_choice = body.get("tool_choice", "auto")
    stream_options = body.get("stream_options")
    include_usage = bool(stream_options.get("include_usage")) if isinstance(stream_options, dict) else False

    try:
        await _ensure_ready()
    except DeepSeekUIError as exc:
        _log(f"✖ {exc}")
        return JSONResponse({"error": {"message": str(exc), "type": "deepseek_unavailable"}}, status_code=503)
    except Exception as exc:
        _log(f"✖ Playwright error: {exc}")
        return JSONResponse(
            {"error": {"message": f"Playwright error: {exc}", "type": "deepseek_unavailable"}}, status_code=503
        )

    _sync_primed_with_page()
    primed_before = _PRIMED_COUNT
    prompt, is_full_prime = _prepare_window_prompt(messages, tools, tool_choice)
    if not prompt.strip():
        return JSONResponse(
            {"error": {"message": "Empty prompt: в messages нет текста", "type": "invalid_request_error"}},
            status_code=400,
        )

    _log(
        f"→ POST /v1/chat/completions #{_REQUEST_COUNT} | model={model} stream={stream} "
        f"messages={len(messages)} tools={len(tools)} tool_choice={tool_choice!r} prompt={len(prompt)} симв."
        f" {'[полная отправка]' if is_full_prime else '[дельта: только новые сообщения]'}"
    )
    _log_tool_results(messages, since=primed_before)
    if len(prompt) > MAX_PROMPT_CHARS:
        _log(
            f"⚠️ Промпт длинный ({len(prompt)} симв. > {MAX_PROMPT_CHARS}): "
            "{PROVIDER_LABEL} Web может обрезать контекст."
        )

    cid = f"chatcmpl-{int(time.time() * 1000)}"
    created = int(time.time())

    if stream:
        return StreamingResponse(
            _sse_completion(model, prompt, cid, created, include_usage),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        raw = await _collect_via_live_page(prompt)
    except DeepSeekUIError as exc:
        _reset_conversation()
        _log(f"✖ {exc}")
        return JSONResponse({"error": {"message": str(exc), "type": "deepseek_unavailable"}}, status_code=503)
    except Exception as exc:
        _reset_conversation()
        _log(f"✖ Playwright error: {exc}")
        return JSONResponse({"error": {"message": f"Playwright error: {exc}", "type": "server_error"}}, status_code=502)

    clean, calls = parse_tool_calls(raw)
    message: dict[str, Any] = {"role": "assistant", "content": clean if clean else (None if calls else "")}
    finish_reason = "stop"
    if calls:
        message["tool_calls"] = calls
        finish_reason = "tool_calls"
        _log("🔧 tool_calls: " + ", ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in calls))
    else:
        _log(f"✔ Ответ без tool_calls: {len(clean)} симв.")

    return {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": _usage(prompt, raw),
    }


@app.post("/new-chat")
async def new_chat():
    async with _LOCK:
        try:
            page = await _ensure_page()
            await page.goto(CHAT_URL, wait_until="domcontentloaded", timeout=60000)
            await asyncio.sleep(1.0)
            await _log_auth_state(page)
        except DeepSeekUIError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Не удалось открыть новый чат: {exc}") from exc
    _reset_conversation()
    _log("🆕 Новый чат открыт")
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
async def index():
    base_url = f"http://{HOST}:{PORT}/v1"
    aliases_html = ", ".join(f"<code>{html.escape(name)}</code>" for name in MODEL_ALIASES)
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{PROVIDER_LABEL} Local API</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{margin:0;padding:28px;background:#0f1117;color:#e6eaf2;font-family:system-ui,-apple-system,sans-serif;line-height:1.55}}
a{{color:#7aa7ff}} code{{background:#171a23;padding:2px 6px;border-radius:4px;font-size:0.95em}}
pre{{background:#171a23;padding:12px 14px;border-radius:8px;overflow:auto}}
.card{{max-width:820px;margin:0 auto}}
button{{background:#4f8cff;color:#fff;border:0;border-radius:8px;padding:9px 16px;cursor:pointer;font-weight:600}}
.badge{{display:inline-block;background:#1c2432;border:1px solid #2a3446;border-radius:999px;padding:2px 10px;font-size:12px;margin-right:6px}}
</style></head><body><div class="card">
<h2>{PROVIDER_LABEL} Local OpenAI API v{VERSION}</h2>
<p><span class="badge">tool calling</span><span class="badge">SSE streaming</span><span class="badge">очередь запросов</span></p>
<p>Войди в аккаунт в открывшемся окне Chromium с <b>{CHAT_URL}</b> — сессия сохранится между запусками.</p>
<p>Base URL: <code>{base_url}</code><br>
Model: <code>{DEFAULT_MODEL}</code> (алиасы: {aliases_html})<br>
API Key: <code>любой</code> (или значение <code>API_KEY</code>, если он задан)</p>
<p>Эндпоинты: <code>GET /health</code>, <code>GET /v1/models</code>, <code>POST /v1/chat/completions</code>,
<code>POST /new-chat</code></p>
<p>Вызов инструмента в ответе модели:
<pre>&lt;&lt;&lt;TOOL_CALL&gt;&gt;&gt;{{"name":"read_file","arguments":{{"path":"app.py"}}}}&lt;&lt;&lt;END_TOOL_CALL&gt;&gt;&gt;</pre>
API вырезает этот блок из <code>content</code> и возвращает его как <code>tool_calls</code> с
<code>finish_reason: "tool_calls"</code> (в том числе в SSE-потоке).</p>
<button onclick="fetch('/new-chat',{{method:'POST'}}).then(r=>r.json()).then(alert.bind(null,'Новый чат открыт'))">Новый чат</button>
</div></body></html>"""


if __name__ == "__main__":
    import uvicorn

    url = f"http://{HOST}:{PORT}"
    print("=" * 60)
    print(f"  {PROVIDER_LABEL} Local OpenAI API v{VERSION}")
    print("=" * 60)
    print(f"1. Сейчас откроется окно браузера с {CHAT_URL}.")
    print(f"2. Войди в свой аккаунт {PROVIDER_LABEL} (один раз — сессия сохранится).")
    print("3. НЕ закрывай это окно и консоль (можно просто свернуть).")
    print("")
    print("Данные для подключения в Kilo Code / OpenCode / Cline / Cursor / Aider:")
    print(f"  Base URL: {url}/v1")
    print(f"  Model:    {DEFAULT_MODEL}")
    print("  API Key:  любой (например, local)")
    print("")
    print("Agent-режим: tools / tool_choice / tool_calls / role=tool — поддерживаются.")
    print("Стриминг: stream=true (SSE), служебные теги вызовов в поток не попадают.")
    print("")
    print(f"Статус / Новый чат: {url}")
    print("=" * 60 + "\n")
    uvicorn.run(app, host=HOST, port=PORT)
