import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1]); dirs = sys.argv[2].split(","); skip = set(sys.argv[3].split(","))
def fsha(p):
    h = hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()
h = hashlib.sha256()
for d in dirs:
    base = root / d
    if not base.exists(): continue
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(root)
        if p.is_dir() or any(part in skip for part in rel.parts) or p.suffix == ".pyc": continue
        h.update(f"{rel.as_posix()}\0{fsha(p)}\n".encode())
print(h.hexdigest())
