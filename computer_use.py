"""Локальный хелпер управления мышью/клавиатурой для Kilo Code + веб-модели.

Команды (вызываются моделью через bash-инструмент Kilo, НЕ напрямую из app.py):

    python computer_use.py size
    python computer_use.py position
    python computer_use.py move 100 200
    python computer_use.py click 100 200 [--button left|right|middle] [--clicks 1]
    python computer_use.py scroll 100 200 -3
    python computer_use.py type "текст"
    python computer_use.py hotkey ctrl+c
    python computer_use.py press enter
    python computer_use.py wait 1.5
    python computer_use.py screenshot [PATH]

Мутирующие действия (move/click/scroll/type/hotkey/press) требуют
COMPUTER_USE_ALLOW=1 в окружении — предохранитель от случайных кликов.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from typing import Any

_MUTATING = {"move", "click", "scroll", "type", "hotkey", "press"}


def _load_pyautogui() -> Any:
    try:
        import pyautogui
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise RuntimeError(
            "PyAutoGUI не установлен. Поставь его в тот же python: "
            "python -m pip install pyautogui"
        ) from exc
    pyautogui.FAILSAFE = True  # мышь в угол экрана -> аварийный выход
    return pyautogui


def _allow_ok(action: str) -> bool:
    if action not in _MUTATING:
        return True
    value = os.environ.get("COMPUTER_USE_ALLOW", "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    print(
        f"Refusing '{action}': set COMPUTER_USE_ALLOW=1 to allow mouse/keyboard control.",
        file=sys.stderr,
    )
    return False


def _type_unicode_windows(text: str) -> bool:
    """Печатает unicode-текст на Windows через SendInput (pyautogui умеет только ASCII)."""
    try:
        import ctypes
        from ctypes import wintypes

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p),
            ]

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

        class INPUT(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]

        KEYEVENTF_KEYUP = 0x0002
        KEYEVENTF_UNICODE = 0x0004
        data = text.encode("utf-16-le", "surrogatepass")
        units = [int.from_bytes(data[i : i + 2], "little") for i in range(0, len(data), 2)]
        inputs: list[INPUT] = []
        for unit in units:
            down = INPUT(ki=KEYBDINPUT(wVk=0, wScan=unit, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=None))
            up = INPUT(
                ki=KEYBDINPUT(
                    wVk=0, wScan=unit, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=None
                )
            )
            inputs.extend([down, up])
        if not inputs:
            return True
        arr = (INPUT * len(inputs))(*inputs)
        sent = ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
        return sent == len(inputs)
    except Exception:
        return False


def _type_text(pag: Any, text: str) -> None:
    if sys.platform.startswith("win") and any(ord(ch) > 127 for ch in text):
        if _type_unicode_windows(text):
            return
    pag.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local mouse/keyboard helper (computer_use.py)")
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("size", help="размер экрана")
    sub.add_parser("position", help="текущие координаты мыши")

    p_move = sub.add_parser("move", help="переместить мышь")
    p_move.add_argument("x", type=int)
    p_move.add_argument("y", type=int)

    p_click = sub.add_parser("click", help="кликнуть по координатам")
    p_click.add_argument("x", type=int)
    p_click.add_argument("y", type=int)
    p_click.add_argument("--button", choices=["left", "right", "middle"], default="left")
    p_click.add_argument("--clicks", type=int, default=1)

    p_scroll = sub.add_parser("scroll", help="скролл на координатах (отрицательный — вниз)")
    p_scroll.add_argument("x", type=int)
    p_scroll.add_argument("y", type=int)
    p_scroll.add_argument("amount", type=int)

    p_type = sub.add_parser("type", help="напечатать текст")
    p_type.add_argument("text")

    p_hotkey = sub.add_parser("hotkey", help="горячие клавиши, например ctrl+c")
    p_hotkey.add_argument("keys", nargs="+")

    p_press = sub.add_parser("press", help="нажать клавишу, например enter")
    p_press.add_argument("key")

    p_wait = sub.add_parser("wait", help="подождать секунд")
    p_wait.add_argument("seconds", type=float)

    p_shot = sub.add_parser("screenshot", help="сохранить скриншот PNG")
    p_shot.add_argument("path", nargs="?", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    action = str(args.action)
    if not _allow_ok(action):
        return 2
    try:
        if action == "wait":
            time.sleep(max(0.0, min(float(args.seconds), 30.0)))
            print(f"OK wait {args.seconds}")
            return 0
        pag = _load_pyautogui()
        if action == "size":
            w, h = pag.size()
            print(f"OK size {w} {h}")
        elif action == "position":
            pos = pag.position()
            print(f"OK position {pos.x} {pos.y}")
        elif action == "move":
            pag.moveTo(args.x, args.y, duration=0)
            print(f"OK move {args.x} {args.y}")
        elif action == "click":
            pag.click(args.x, args.y, clicks=max(1, int(args.clicks)), button=args.button)
            print(f"OK click {args.x} {args.y} {args.button} x{args.clicks}")
        elif action == "scroll":
            pag.moveTo(args.x, args.y, duration=0)
            pag.scroll(int(args.amount))
            print(f"OK scroll {args.x} {args.y} {args.amount}")
        elif action == "type":
            _type_text(pag, str(args.text))
            print("OK type")
        elif action == "hotkey":
            keys: list[str] = []
            for part in args.keys:
                keys.extend([k.strip().lower() for k in str(part).split("+") if k.strip()])
            pag.hotkey(*keys)
            print("OK hotkey " + "+".join(keys))
        elif action == "press":
            pag.press(str(args.key).lower())
            print(f"OK press {args.key}")
        elif action == "screenshot":
            path = str(args.path or os.path.join(tempfile.gettempdir(), "computer_use_screenshot.png"))
            parent = os.path.dirname(os.path.abspath(path))
            os.makedirs(parent, exist_ok=True)
            pag.screenshot().save(path)
            print(f"OK screenshot {path}")
        else:  # pragma: no cover
            print(f"Unknown action {action}", file=sys.stderr)
            return 2
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except Exception as exc:  # pragma: no cover - зависит от GUI-сессии
        print(f"Error: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
