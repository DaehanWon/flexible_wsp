#!/bin/bash
# Server status page (theo 2026-12-01): cs103 GPU1-4, MLML per GPU, penguin with temperatures, behind a password at
# https://status-1.prefrontalpenguin.com. Three local processes, all read only towards the servers:
#   collector  1.0/status/collect.py  -> 1.0/status/out/status.json (through scripts/cs103.sh|penguin.sh|mlml.sh hw)
#   gate       1.0/status/serve.py    -> 127.0.0.1:8775, password required, serves only index.html and status.json
#   tunnel     cloudflared 'server-status' -> 127.0.0.1:8775
#
#   scripts/status_page.sh setup      once: create the tunnel and point the domain at it
#   scripts/status_page.sh start      start (or restart) all three in the background
#   scripts/status_page.sh stop       stop all three (only the PIDs this script started)
#   scripts/status_page.sh status
#   scripts/status_page.sh password   give this page its own password (default: the WSP dashboard's, dashboard/.auth)
set -eu
cd "$(dirname "$0")/.."
DOMAIN=${STATUS_DOMAIN:-status-1.prefrontalpenguin.com}
TUNNEL=${STATUS_TUNNEL:-server-status}
PORT=8775
D=1.0/status
PIDS=$D/.pids
mkdir -p "$D/out"

alive() { [ -f "$PIDS" ] && awk '{print $2}' "$PIDS" | while read -r p; do kill -0 "$p" 2>/dev/null && echo "$p"; done; }
# Each process gets a session of its own (setsid), so it keeps running when the shell or Claude session that started it
# ends (12-01 16:1x: all three died together with the session that had started them). Written inline (not as a shell
# function, which `&` would run in a subshell) so the pid stays the same through nohup -> python -> exec and $! is the
# real process.
SETSID='import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])'

case "${1:-status}" in
setup)
  command -v cloudflared >/dev/null || { echo "cloudflared가 없습니다: brew install cloudflared"; exit 1; }
  [ -f "$HOME/.cloudflared/cert.pem" ] || { echo "Cloudflare 로그인이 필요합니다: cloudflared tunnel login"; exit 1; }
  cloudflared tunnel list 2>/dev/null | grep -q " $TUNNEL " || cloudflared tunnel create "$TUNNEL"
  cloudflared tunnel route dns "$TUNNEL" "$DOMAIN"
  echo "준비 끝: scripts/status_page.sh start"
  ;;
password)
  python3 - "$D/.auth" <<'PY'
import getpass, hashlib, json, os, sys
a = getpass.getpass("새 비밀번호: ")
b = getpass.getpass("한 번 더: ")
if a != b or len(a) < 8:
    sys.exit("두 입력이 다르거나 8자보다 짧습니다. 다시 실행해 주세요.")
salt = os.urandom(16)
h = hashlib.pbkdf2_hmac("sha256", a.encode(), salt, 200_000)
with open(sys.argv[1], "w") as f:
    json.dump(dict(salt=salt.hex(), hash=h.hex(), iters=200_000), f)
os.chmod(sys.argv[1], 0o600)
print("비밀번호를 저장했습니다. (해시만 저장됩니다)")
PY
  if [ -n "$(alive)" ]; then "$0" start; echo "다시 켜서 새 비밀번호를 적용했습니다."; fi
  ;;
start)
  [ -f "$D/.auth" ] || [ -f dashboard/.auth ] || { echo "비밀번호가 없습니다: scripts/status_page.sh password"; exit 1; }
  "$0" stop >/dev/null 2>&1 || true
  : > "$PIDS"
  nohup python3 -c "$SETSID" python3 "$D/collect.py" >> "$D/out/collect.log" 2>&1 < /dev/null &
  echo "collector $!" >> "$PIDS"
  nohup python3 -c "$SETSID" python3 "$D/serve.py" "$PORT" >> "$D/out/serve.log" 2>&1 < /dev/null &
  echo "gate $!" >> "$PIDS"
  if cloudflared tunnel list 2>/dev/null | grep -q " $TUNNEL "; then
    nohup python3 -c "$SETSID" cloudflared tunnel run --url "http://127.0.0.1:$PORT" "$TUNNEL" >> "$D/out/tunnel.log" 2>&1 < /dev/null &
    echo "tunnel $!" >> "$PIDS"
    echo "https://$DOMAIN (비밀번호 필요) · 이 Mac에서는 http://127.0.0.1:$PORT (같은 비밀번호)"
  else
    echo "터널이 아직 없습니다(scripts/status_page.sh setup). 지금은 이 Mac의 http://127.0.0.1:$PORT 에서만 열립니다."
  fi
  ;;
stop)
  if [ -f "$PIDS" ]; then
    P=$(awk '{print $2}' "$PIDS" | tr '\n' ' ')
    # the collector's helper scripts run in their own process groups: end them too (ours, by PID)
    C=$(awk '$1 == "collector" {print $2}' "$PIDS")
    K=""; [ -n "$C" ] && for k in $(pgrep -P "$C" 2>/dev/null); do K="$K $k $(pgrep -P "$k" 2>/dev/null | tr '\n' ' ')"; done
    kill $P $K 2>/dev/null || true
    for i in $(seq 1 20); do                                  # wait until they are gone (the gate must free its port)
      left=""; for p in $P; do kill -0 "$p" 2>/dev/null && left="$left $p"; done
      [ -z "$left" ] && break; sleep 0.25
    done
    [ -n "$left" ] && kill -9 $left 2>/dev/null || true
    rm -f "$PIDS"
  fi
  ;;
status)
  if [ -f "$PIDS" ]; then
    while read -r name p; do
      if kill -0 "$p" 2>/dev/null; then echo "$name 살아 있음 (pid $p)"; else echo "$name 꺼짐"; fi
    done < "$PIDS"
  else
    echo "꺼짐"
  fi
  ;;
*) echo "usage: $0 {setup|start|stop|status|password}" >&2; exit 64 ;;
esac
