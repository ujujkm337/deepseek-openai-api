#!/usr/bin/env bash
set -e

# --- Сначала выбор провайдера: DeepSeek или Qwen ---
PROVIDER_INPUT="${PROVIDER:-${AI_PROVIDER:-}}"
PROVIDER_INPUT="$(printf '%s' "$PROVIDER_INPUT" | tr '[:upper:]' '[:lower:]')"
DEFAULT_PROVIDER="deepseek"
DEFAULT_NUMBER="1"
if [ "$PROVIDER_INPUT" = "qwen" ]; then
  DEFAULT_PROVIDER="qwen"
  DEFAULT_NUMBER="2"
fi
MENU_USED=0
case "$(printf '%s' "${SKIP_PROVIDER_CHOICE:-}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on)
    PROVIDER_INPUT="$DEFAULT_PROVIDER"
    ;;
  *)
    MENU_USED=1
    echo ""
    echo "Выберите веб-интерфейс, через который работать:"
    echo "  1) DeepSeek — https://chat.deepseek.com"
    echo "  2) Qwen     — https://chat.qwen.ai"
    choice=""
    read -rp "Введите 1 или 2 [$DEFAULT_NUMBER]: " choice < /dev/tty || choice=""
    case "$(printf '%s' "$choice" | tr '[:upper:]' '[:lower:]')" in
      2|qwen) PROVIDER_INPUT="qwen" ;;
      1|deepseek) PROVIDER_INPUT="deepseek" ;;
      "") PROVIDER_INPUT="$DEFAULT_PROVIDER" ;;
      *) PROVIDER_INPUT="$DEFAULT_PROVIDER" ;;
    esac
    ;;
esac

if [ "$PROVIDER_INPUT" = "qwen" ]; then
  PROVIDER_LABEL="Qwen"
  DEFAULT_MODEL_NAME="qwen-web"
  DEFAULT_CHAT_URL="https://chat.qwen.ai"
else
  PROVIDER_INPUT="deepseek"
  PROVIDER_LABEL="DeepSeek"
  DEFAULT_MODEL_NAME="deepseek-web"
  DEFAULT_CHAT_URL="https://chat.deepseek.com"
fi
export PROVIDER="$PROVIDER_INPUT"
export COMPUTER_USE="1"
if [ "$MENU_USED" = "1" ] || { [ -z "${CHAT_URL:-}" ] && [ -z "${DEEPSEEK_URL:-}" ]; }; then
  export CHAT_URL="$DEFAULT_CHAT_URL"
fi
if [ "$MENU_USED" = "1" ] || [ -z "${MODEL_NAME:-}" ]; then
  export MODEL_NAME="$DEFAULT_MODEL_NAME"
fi
CHAT_URL_EFFECTIVE="${CHAT_URL:-${DEEPSEEK_URL:-$DEFAULT_CHAT_URL}}"
echo ""
echo "Выбран провайдер: $PROVIDER_LABEL ($CHAT_URL_EFFECTIVE), модель: $MODEL_NAME"

# --- Выбор браузера: встроенный Chromium или обычный Chrome через CDP ---
BROWSER_CHOICE_DEFAULT="1"
if [ "${BROWSER_MODE:-}" = "cdp" ] || [ -n "${CDP_URL:-}" ]; then
  BROWSER_CHOICE_DEFAULT="2"
fi
BROWSER_CHOICE="$BROWSER_CHOICE_DEFAULT"
case "$(printf '%s' "${SKIP_BROWSER_CHOICE:-}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on)
    ;;
  *)
    echo ""
    echo "Выберите браузер:"
    echo "  1) Встроенный Chromium — отдельное окно Playwright"
    echo "  2) Мой обычный Chrome (CDP) — логин и проверки как в обычном браузере"
    bchoice=""
    read -rp "Введите 1 или 2 [$BROWSER_CHOICE_DEFAULT]: " bchoice < /dev/tty || bchoice=""
    case "$(printf '%s' "$bchoice" | tr '[:upper:]' '[:lower:]')" in
      2|cdp|chrome) BROWSER_CHOICE="2" ;;
      1) BROWSER_CHOICE="1" ;;
      *) BROWSER_CHOICE="$BROWSER_CHOICE_DEFAULT" ;;
    esac
    ;;
esac
if [ "$BROWSER_CHOICE" = "2" ]; then
  export BROWSER_MODE="cdp"
  if [ -z "${CDP_URL:-}" ]; then
    export CDP_URL="http://127.0.0.1:9222"
  fi
  echo ""
  echo "Режим браузера: обычный Chrome через CDP ($CDP_URL). Запусти Chrome с --remote-debugging-port=9222 и войди там при необходимости."
else
  unset BROWSER_MODE CDP_URL
  echo ""
  echo "Режим браузера: встроенный Chromium (Playwright)"
fi

DIR="$HOME/.deepseek-openai-api/app"
mkdir -p "$DIR"
REPO_RAW="https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main"
T="$(date +%s)"

fuser -k 3080/tcp 2>/dev/null || true

curl -fsSL "$REPO_RAW/app.py?t=$T" -o "$DIR/app.py"
curl -fsSL "$REPO_RAW/requirements.txt?t=$T" -o "$DIR/requirements.txt"
curl -fsSL "$REPO_RAW/computer_use.py?t=$T" -o "$DIR/computer_use.py"

if [ ! -d "$DIR/.venv" ]; then
  python3 -m venv "$DIR/.venv"
fi
"$DIR/.venv/bin/pip" install -q --upgrade pip
"$DIR/.venv/bin/pip" install -q -r "$DIR/requirements.txt"
"$DIR/.venv/bin/playwright" install chromium

echo ""
echo "Запуск $PROVIDER_LABEL Local OpenAI API..."
exec "$DIR/.venv/bin/python" "$DIR/app.py"
