#!/usr/bin/env python3
"""Server status page, web side: a password gate that serves exactly two files on 127.0.0.1:<port> (default 8775).
  /             -> 1.0/status/index.html
  /status.json  -> 1.0/status/out/status.json (written by collect.py)
The Cloudflare tunnel 'server-status' (https://status-1.prefrontalpenguin.com) points here, so every request needs the
password (HTTP Basic, any user name). Only a salted pbkdf2 hash is read: 1.0/status/.auth when it exists (set with
`scripts/status_page.sh password`), otherwise the WSP dashboard's dashboard/.auth, i.e. the same password as that dashboard.
"""
import base64
import hashlib
import hmac
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8775
AUTH_FILE = HERE / ".auth" if (HERE / ".auth").exists() else REPO / "dashboard" / ".auth"
if os.environ.get("STATUS_AUTH_FILE"):         # tests only: a throwaway hash on a temporary port
    AUTH_FILE = Path(os.environ["STATUS_AUTH_FILE"])
AUTH = json.loads(AUTH_FILE.read_text())
FILES = {"/": (HERE / "index.html", "text/html; charset=utf-8"),
         "/index.html": (HERE / "index.html", "text/html; charset=utf-8"),
         "/status.json": (HERE / "out" / "status.json", "application/json")}
OK = set()                                     # sha256 of Authorization headers already checked (the page polls)


def allowed(header):
    if not header or not header.startswith("Basic "):
        return False
    key = hashlib.sha256(header.encode()).hexdigest()
    if key in OK:
        return True
    try:
        pw = base64.b64decode(header[6:]).decode().split(":", 1)[1]
    except Exception:
        return False
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(AUTH["salt"]), AUTH["iters"]).hex()
    if hmac.compare_digest(h, AUTH["hash"]):
        OK.add(key)
        return True
    time.sleep(1.0)                            # slow down guessing
    return False


class Gate(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def head(self, code, ctype=None, length=0):
        self.send_response(code)
        if ctype:
            self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Robots-Tag", "noindex, nofollow")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not allowed(self.headers.get("Authorization")):
            self.head(401)
            self.send_header("WWW-Authenticate", 'Basic realm="server status", charset="UTF-8"')
            self.end_headers()
            return
        f = FILES.get(self.path.split("?", 1)[0])
        if not f or not f[0].exists():
            self.head(404)
            self.end_headers()
            return
        body = f[0].read_bytes()
        self.head(200, f[1], len(body))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Gate).serve_forever()
