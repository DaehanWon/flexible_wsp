#!/usr/bin/env python3
"""Local server behind the dashboard's password gate (127.0.0.1:8767).

- GET/HEAD of any other path: the published files in 1.0/dashboard/publish/ (what `python3 -m http.server` did).
- GET /api/req?id=<request id>&a=done|answer&t=<text>: theo's reply to one request in the red box at the top of the
  dashboard (theo, 2026-12-01: each request gets a "resolved" button or an answer field, and the coordinator then
  retries on its own). One JSON line is appended to 1.0/ops/requests_events.jsonl; the coordinator watches that file.
  GET, not POST, because the password gate (scripts/dashboard_public.sh) forwards GET and HEAD only.
Binds to 127.0.0.1 only; the outside world reaches it only through the gate.

    nohup python3 1.0/ops/dash_server.py > 1.0/ops/dash_server.log 2>&1 &
"""
import datetime as dt
import fcntl
import json
import os
import sys
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "1.0" / "dashboard" / "publish"
REQ = ROOT / "1.0" / "ops" / "requests.yaml"
EVENTS = ROOT / "1.0" / "ops" / "requests_events.jsonl"
KST = dt.timezone(dt.timedelta(hours=9))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8767


def load_requests():
    try:
        d = yaml.safe_load(REQ.read_text()) or {}
    except (OSError, yaml.YAMLError):
        d = {}
    return [i for i in d.get("open") or [] if isinstance(i, dict) and i.get("id") and i.get("ask")]


def open_ids():
    return {str(i["id"]) for i in load_requests()}


def last_events():
    """the latest reply per request id from requests_events.jsonl"""
    out = {}
    try:
        for line in EVENTS.read_text().splitlines():
            try:
                ev = json.loads(line)
                out[ev["id"]] = ev
            except (ValueError, KeyError):
                continue
    except OSError:
        pass
    return out


def requests_payload():
    """what the red box at the top of the dashboard shows (read live on every page load and every 30 s)"""
    ev = last_events()
    return {"open": [dict(i, last_event=ev.get(str(i["id"]))) for i in load_requests()],
            "served_at": dt.datetime.now(KST).isoformat(timespec="seconds")}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[dash %s] %s\n" % (dt.datetime.now(KST).strftime("%H:%M:%S"), fmt % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        if u.path == "/api/requests":
            return self._json(200, requests_payload())
        if u.path == "/api/version":
            # the published page's identity; open pages poll it and reload themselves when it changes (theo, 12-01)
            try:
                st = (PUB / "index.html").stat()
                v = f"{st.st_mtime_ns}-{st.st_size}"
            except OSError:
                v = ""
            return self._json(200, {"v": v})
        if u.path == "/api/req":
            q = urllib.parse.parse_qs(u.query)
            rid, act = (q.get("id") or [""])[0], (q.get("a") or [""])[0]
            text = (q.get("t") or [""])[0][:2000]
            if rid not in open_ids() or act not in ("done", "answer") or (act == "answer" and not text.strip()):
                return self._json(400, {"ok": False, "error": "unknown request id, action, or empty answer"})
            ev = {"at": dt.datetime.now(KST).isoformat(timespec="seconds"), "id": rid, "action": act, "text": text}
            with open(EVENTS, "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            return self._json(200, {"ok": True, "at": ev["at"]})
        return super().do_GET()


def main():
    PUB.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), partial(Handler, directory=str(PUB)))
    print(f"dash_server on 127.0.0.1:{PORT}, files {PUB}, events {EVENTS}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
