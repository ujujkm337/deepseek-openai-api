#!/usr/bin/env bash
set -e
DIR="$HOME/.deepseek-openai-api/app"
mkdir -p "$DIR"
REPO_RAW="https://raw.githubusercontent.com/ujujkm337/deepseek-openai-api/main"
T="$(date +%s)"

fuser -k 3080/tcp 2>/dev/null || true

curl -fsSL "$REPO_RAW/app.py?t=$T" -o "$DIR/app.py"
curl -fsSL "$REPO_RAW/requirements.txt?t=$T" -o "$DIR/requirements.txt"

if [ ! -d "$DIR/.venv" ]; then
  python3 -m venv "$DIR/.venv"
fi
"$DIR/.venv/bin/pip" install -q --upgrade pip
"$DIR/.venv/bin/pip" install -q -r "$DIR/requirements.txt"
"$DIR/.venv/bin/playwright" install chromium

echo ""
echo "Запуск DeepSeek Local OpenAI API..."
exec "$DIR/.venv/bin/python" "$DIR/app.py"
