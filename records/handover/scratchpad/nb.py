import json, sys
p = sys.argv[1]
nb = json.load(open(p))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    print(f"######## cell {i} ({c['cell_type']}, {len(src)} chars)")
    if len(sys.argv) > 2 and str(i) not in sys.argv[2].split(","):
        print(src[:300])
        continue
    print(src)
