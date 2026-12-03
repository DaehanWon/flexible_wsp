import sys, collections
rows = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    p = line.strip().split("\t")
    if len(p) != 4: continue
    task, item, seed, v = p[0], int(p[1]), int(p[2]), float(p[3])
    rows[(task, item)][seed] = v
for task in sorted(set(k[0] for k in rows)):
    ks = sorted(k for k in rows if k[0] == task)
    print("==", task)
    per_seed = collections.defaultdict(list)
    for k in ks:
        s = rows[k]
        print("  item", k[1], " ".join(f"s{sd}:{v:.2f}" for sd, v in sorted(s.items())), " mean", round(sum(s.values()) / len(s), 3))
        for i, (sd, v) in enumerate(sorted(s.items())): per_seed[i].append(v)
    for i, vs in sorted(per_seed.items()):
        print(f"  seed#{i+1}: n {len(vs)} mean {sum(vs)/len(vs):.3f}")
