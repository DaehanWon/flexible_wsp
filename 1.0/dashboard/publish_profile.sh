#!/usr/bin/env bash
# Build the public dashboard and push it to minjunjee/profile-site, which Vercel deploys to
# minjunjee.com/dashboard/flexible_wsp (user 2026-12-03: no login on the page).
#   bash 1.0/dashboard/publish_profile.sh          one build + push (skips the push when nothing changed)
# Reads: cs103 run status.json (ssh key alias, read only), penguin run status.json, cs103 GPU 1-7 numbers.
# Writes: only dashboard/flexible_wsp/index.html in the profile-site clone.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SITE=${PROFILE_SITE:-/home/penguin/profile-site}
TMP=$(mktemp -d "$HOME/.fwsp_dash.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cd "$REPO"

timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - cs103' \
  < 1.0/dashboard/profile_snapshot.py > "$TMP/cs103.json" || echo "[]" > "$TMP/cs103.json"
python3 1.0/dashboard/profile_snapshot.py penguin /home/penguin/Flexible_WSP/1.0/runs > "$TMP/penguin.json" || echo "[]" > "$TMP/penguin.json"
timeout 90 bash scripts/cs103k.sh gpus > "$TMP/gpus.txt" 2>/dev/null || true

# FLOPs from the run records (1.0/tools/flops_backfill.py writes profile_data/flops.json)
if [ "${SKIP_FLOPS:-0}" != 1 ]; then
  timeout 300 ssh -o BatchMode=yes -o ConnectTimeout=20 cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && nice python3 - .' \
    < 1.0/tools/flops_collect.py > "$TMP/fl_cs103.json" \
  && timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=20 cs103 'cd /data/daehan/Flexible_WSP/1.0/runs/mlml && nice python3 - .' \
    < 1.0/tools/flops_collect.py > "$TMP/fl_mlml.json" \
  && timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=20 cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && nice python3 -' \
    < 1.0/tools/flops_merge_extract.py > "$TMP/merges.json" \
  && python3 1.0/tools/flops_collect.py /home/penguin/Flexible_WSP/1.0/runs > "$TMP/fl_penguin.json" \
  && python3 1.0/tools/flops_backfill.py --sessions cs103="$TMP/fl_cs103.json" --sessions mlml="$TMP/fl_mlml.json" \
       --sessions penguin="$TMP/fl_penguin.json" --merges "$TMP/merges.json" \
  || echo "FLOPs refresh failed; the previous flops.json stays"
fi
# cells of experiments whose runs finished (one fill script per experiment that has one)
for f in 1.0/dashboard/profile_fill/*.py; do
  [ -f "$f" ] || continue
  timeout 600 python3 "$f" || echo "fill failed: $f"
done

git -C "$SITE" pull -q --rebase --autostash origin main
mkdir -p "$SITE/dashboard/flexible_wsp"
python3 1.0/dashboard/build_profile.py --out "$SITE/dashboard/flexible_wsp/index.html" \
  --snap "$TMP/cs103.json" --snap "$TMP/penguin.json" --gpus "$TMP/gpus.txt"

cd "$SITE"
if git diff --quiet -- dashboard/flexible_wsp/index.html && git ls-files --error-unmatch dashboard/flexible_wsp/index.html >/dev/null 2>&1; then
  echo "no change"; exit 0
fi
git add dashboard/flexible_wsp/index.html
git commit -q -m "대시보드 flexible_wsp 갱신: $(TZ=Asia/Seoul date '+%m-%d %H:%M') KST" -- dashboard/flexible_wsp/index.html
for i in 1 2 3 4; do
  git pull -q --rebase --autostash origin main && git push -q origin HEAD:main && break
  sleep $((i * 5))
done
git fetch -q origin && [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && echo "pushed $(git rev-parse --short HEAD)"
