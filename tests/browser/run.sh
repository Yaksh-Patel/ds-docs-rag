#!/bin/sh
# Drive the chat page in a real Chrome: sh tests/browser/run.sh [SCREENSHOT_DIR]
# Needs Node, Chrome, and Ollama running with the models. Takes about a minute. Chrome elsewhere: CHROME=/path/to/chrome
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
SHOTS=${1:-$(mktemp -d)}
mkdir -p "$SHOTS"
SHOTS=$(cd "$SHOTS" && pwd)
[ -d tests/browser/node_modules ] || (cd tests/browser && npm ci --silent) || exit 1
$PY -m docrag.web --no-open --phone --port 8117 > "$SHOTS/server.log" 2>&1 & A=$!
OLLAMA_HOST_URL=http://127.0.0.1:1 $PY -m docrag.web --no-open --port 8119 > "$SHOTS/server-no-ollama.log" 2>&1 & B=$!
trap 'kill $A $B 2>/dev/null; wait 2>/dev/null; rm -f "$SHOTS/server.log"' EXIT # the log holds the phone key
for _ in 1 2 3 4 5 6 7 8 9 10; do
  curl -s -o /dev/null http://127.0.0.1:8117/ && curl -s -o /dev/null http://127.0.0.1:8119/ && break
  sleep 1
done
bad=0
node tests/browser/web.mjs "$SHOTS" http://127.0.0.1:8117 http://127.0.0.1:8119 || bad=1
node tests/browser/atlas.mjs "$SHOTS" http://127.0.0.1:8117 || bad=1
LINK=$(grep -o 'http://[^ ]*key=[^ ]*' "$SHOTS/server.log")
if [ -n "$LINK" ]; then node tests/browser/phone.mjs "$SHOTS" "$LINK" || bad=1
else echo "SKIP phone: no Wi-Fi address"; cat "$SHOTS/server.log"; fi
echo "screenshots: $SHOTS"
[ $bad = 0 ] && echo "browser checks passed" || { echo "browser checks FAILED"; exit 1; }
