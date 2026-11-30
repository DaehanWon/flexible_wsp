#!/usr/bin/env python3
"""Publish the last build that passed check_dashboard.py (directive v2 §5.1: never publish an unchecked page).

    python3 1.0/dashboard/publish.py [--root X]

check_dashboard.py checks a snapshot of out/index.html and, on a pass, keeps exactly those bytes as
out/checked.html with their sha256 in out/check_pass.json. This file publishes only that snapshot:
  - refuses (exit 1) when check_pass.json or checked.html is missing, the hash does not match, or
    check_fail.txt is newer than the pass (the latest check failed);
  - writes publish/index.html (served by the local web server behind the public URL) and last_good.html
    atomically: temp file in the same folder, then os.replace.
check_dashboard.py calls publish() itself after a pass; watch.py calls this file again, which is harmless.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def atomic_write(dst, data):
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + dst.name + ".", dir=dst.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def publish(dash):
    out = dash / "out"
    try:
        meta = json.loads((out / "check_pass.json").read_text())
        data = (out / "checked.html").read_bytes()
    except FileNotFoundError as e:
        raise SystemExit(f"publish: no passed check to publish ({e.filename})")
    if hashlib.sha256(data).hexdigest() != meta.get("sha256"):
        raise SystemExit("publish: checked.html does not match the hash recorded by the check")
    fail = dash / "check_fail.txt"
    if fail.exists() and fail.stat().st_mtime > meta.get("passed_at_epoch", 0):
        raise SystemExit("publish: the latest check failed (check_fail.txt is newer than the last pass)")
    pub = dash / "publish" / "index.html"
    if pub.exists() and pub.read_bytes() == data:
        print(f"publish: already published ({meta.get('updated')})")
        return 0
    atomic_write(pub, data)
    atomic_write(dash / "last_good.html", data)
    print(f"publish: published the build of {meta.get('updated')} ({len(data):,} bytes)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent), help="the 1.0/ folder (default: this repo's)")
    return publish(Path(ap.parse_args().root).resolve() / "dashboard")


if __name__ == "__main__":
    sys.exit(main())
