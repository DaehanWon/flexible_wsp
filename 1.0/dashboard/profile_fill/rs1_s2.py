#!/usr/bin/env python3
"""행동 범위 묶음 1(RS1)의 '우리 v9 둘째 시드' 칸을 cs103 실행 파일에서 채운다. 표준 라이브러리만 쓴다.

penguin의 repo에서 돌린다:
    python3 1.0/dashboard/profile_fill/rs1_s2.py --dry-run   # 바뀔 칸과 세션 근거만 찍는다
    python3 1.0/dashboard/profile_fill/rs1_s2.py             # experiments/range_rs1.json을 고쳐 쓴다(바뀐 칸이 있을 때만)

대상 실행: cs103 1.0/runs/1.1_RS_v9_s2_{ocr,tp,drl,fu,iec,ikw,inc,iqt,ide,itl}
(code/v9_e8ef3e7, 첫 시드와 같은 에피소드, 시드 200·201; 1.0/ops/m13/v9_cs103.jobs).

하는 일 (cs103은 읽기만 한다):
 1. rs2.py와 같은 길로 records/handover/scripts/rsuite_rows.py를 cs103 1.0/runs와 1.0/runs/mlml에서 돌려 세션 줄을 받는다.
    MLML에서 먼저 끝난 1.1_MRS_v9s2_ocr(A6000) 줄은 이 칸의 계산에서 뺀다(같은 세션 키라 판정 스크립트가 둘 중
    하나만 남기기 때문이다). 그 값은 range_rs1.json의 'basis가 다른 값' 묶음에 따로 있다.
 2. records/handover/scripts/rsuite_verdict.py를 1.1/prereg/range_suite.json으로 그대로 실행해(runpy)
    표 S의 "ours v9 seed 2"(v9_auto, 시드 + 100) 칸과 inst()·sc()·boot()를 쓴다. 새 계산식은 없다.
 3. JSON에서 fill.kind가 seed2, seed2_summary, seed2_diff인 행만 고친다. 칸은 그 과제군의 예정 세션이 모두 있고
    실행이 state ok로 끝났을 때만 값으로 채운다. 실행 중이면 "도는 중", 대기 줄이면 "아직 없음"이다.
    바뀐 칸이 없으면 파일을 쓰지 않고 0으로 끝난다.
"""
import argparse, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("rs2_helpers", os.path.join(HERE, "rs2.py"))
rs2 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rs2)
DEFAULT_JSON = os.path.join(rs2.REPO, "1.0/dashboard/profile_data/experiments/range_rs1.json")
N2 = "ours v9 seed 2"
O = "ours v9"
PREFIX = "1.1_RS_v9_s2_"
STATUS_PY = r'''
import glob, json, os
out = {}
for d in sorted(glob.glob("1.1_RS_v9_s2_*")):
    try: s = json.load(open(os.path.join(d, "status.json")))
    except Exception: s = {}
    out[os.path.basename(d)] = {k: s.get(k) for k in ("state", "k", "n", "errors", "host", "gpu_type", "started_at", "finished_at")}
print(json.dumps(out))
'''
QUEUED = "대기 줄(1.0/ops/m13/v9_cs103.jobs)에 있고 아직 시작하지 않음"


def f3(x):
    return None if x is None else "%.3f" % x


def med(xs):
    xs = sorted(xs)
    if not xs:
        return "아직 없음"
    n = len(xs)
    return f3(xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)


def family_cell(g, status, fam, runs_planned):
    eps = g["episodes"](fam)
    srows = [g["get"](fam, (sp, ep), sd + 100, "v9_auto", None) for sp, ep, sd in eps]
    srows = [r for r in srows if r is not None]
    runs = sorted({r["run"] for r in srows})
    mean, gk, found, exp, failed = g["S"][N2][fam]
    ok = (exp and found == exp and runs and all(r.startswith(PREFIX) for r in runs)
          and all((status.get(r) or {}).get("state") == "ok" for r in runs))
    if not ok:
        st = [status.get(r) for r in runs_planned if r in status]
        if st:
            return None, "도는 중", "세션 %d/%d, 실행 상태 %s" % (found, exp, ", ".join("%s %s/%s" % (s.get("state"), s.get("k"), s.get("n")) for s in st)), srows, runs
        return None, "아직 없음", QUEUED, srows, runs
    tg = [r.get("target") for r in srows if r.get("target") is not None]
    nbk = sum(r.get("nb_kept") or 0 for r in srows); nbb = sum(r.get("nb_base") or 0 for r in srows)
    gh = [(r.get("cost") or {}).get("gpu_hours_target") for r in srows]; gh = [x for x in gh if isinstance(x, (int, float))]
    vals = {"score": f3(mean), "installed": "넣음" if g["inst"](N2, fam) else "못 넣음", "target": f3(sum(tg) / len(tg)) if tg else "아직 없음",
            "gen_kept": f3(gk), "nb_kept": "%d/%d" % (nbk, nbb), "sessions": "%d/%d" % (found, exp),
            "gpu_h": f3(sum(gh) / len(gh)) if gh else "아직 없음"}
    if failed:
        vals["_note"] = "방법 실패 세션 %d개를 0점으로 셈(13:42 등록)" % failed
    vals["_gh"] = gh
    return vals, "끝", None, srows, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--rows", help="cs103 대신 이 파일의 세션 줄을 쓴다(시험용)")
    args = ap.parse_args()

    text = open(args.json).read()
    doc = json.loads(text)
    raw = open(args.rows).read() if args.rows else rs2.fetch_rows()
    keep = [l for l in raw.splitlines() if l.strip().startswith("{") and not json.loads(l).get("run", "").startswith("1.1_MRS_v9s2_")]
    status = json.loads(rs2.ssh_py(STATUS_PY, rs2.CS103_RUNS))
    g, _out = rs2.run_verdict("\n".join(keep) + "\n", [rs2.SEL1])
    fams = list(g["FAMS"])
    done = {}
    changes = []

    def put(row, key, val, note, src):
        new = {"v": val, "src": src}
        if note:
            new["note"] = note
        if row["cells"].get(key) != new:
            changes.append((row["name"], key, (row["cells"].get(key) or {}).get("v"), val))
            row["cells"][key] = new

    for t in doc["tables"]:
        keys = [c["key"] for c in t["columns"] if c["key"] != "flops"]
        for grp in t["groups"]:
            for row in grp["rows"]:
                spec = row.get("fill") or {}
                if spec.get("kind") != "seed2":
                    continue
                fam = spec["family"]
                vals, st, why, srows, runs = family_cell(g, status, fam, spec["runs"])
                src = ", ".join(spec["runs"]) + " sessions/*/result.json; rsuite_verdict.py 'ours v9 seed 2'"
                if row.get("status") != st:
                    changes.append((row["name"], "status", row.get("status"), st)); row["status"] = st
                if vals:
                    done[fam] = vals
                    for k in keys:
                        put(row, k, vals.get(k, "아직 없음"), vals.get("_note") if k == "score" else None, src)
                    if args.dry_run:
                        print("FILL", row["name"], {k: vals[k] for k in vals if not k.startswith("_")})
                        for r in srows:
                            print("     ", r["run"], r["sid"], "test", r.get("test"), "gen", r.get("gen_kept"), "/", r.get("gen_base"))
                else:
                    for k in keys:
                        put(row, k, st, why, "cs103 1.0/runs/<run>/status.json, 1.0/ops/m13/v9_cs103.jobs")

    # 방법별 요약과 첫 시드 − 둘째 시드: 과제군 10개가 모두 끝났을 때만
    complete = len(done) == len(fams)
    d = [g["sc"](O, f) - g["sc"](N2, f) for f in fams] if complete else []
    for t in doc["tables"]:
        keys = [c["key"] for c in t["columns"] if c["key"] != "flops"]
        for grp in t["groups"]:
            for row in grp["rows"]:
                kind = (row.get("fill") or {}).get("kind")
                if kind not in ("seed2_summary", "seed2_diff"):
                    continue
                src = "1.1_RS_v9_s2_* (cs103); rsuite_verdict.py 표 S, sc(), boot()"
                st = "끝" if complete else ("도는 중" if status else "아직 없음")
                if row.get("status") != st:
                    changes.append((row["name"], "status", row.get("status"), st)); row["status"] = st
                if not complete:
                    for k in keys:
                        put(row, k, st, "끝난 과제군 %d/%d" % (len(done), len(fams)), src)
                    continue
                lb = g["boot"](d, 0.0)[0]; w = sum(1 for x in d if x >= 0.02); l = sum(1 for x in d if x <= -0.02)
                if kind == "seed2_summary":
                    vals = {"score": f3(sum(g["sc"](N2, f) for f in fams) / len(fams)),
                            "installed": "%d/10" % sum(g["inst"](N2, f) for f in fams),
                            "installed_s": "%d/10" % sum(g["inst"](N2, f, 0.5, 0.95) for f in fams),
                            "gen_kept": f3(sum(g["gk"](N2, f) for f in fams) / len(fams)),
                            "sessions": "%d/%d" % (sum(g["S"][N2][f][2] for f in fams), sum(g["S"][N2][f][3] for f in fams)),
                            "diff": "%+.3f" % (sum(d) / len(d)),
                            "gpu_h": med([x for v in done.values() for x in v["_gh"]]),
                            "params": "435,200"}
                    for k in keys:
                        put(row, k, vals.get(k, "아직 없음"), ("하한 %+.3f, 첫 시드 승/패 %d/%d (첫 시드 − 둘째 시드)" % (lb, w, l)) if k == "diff" else None, src)
                else:
                    vals = {"value": "%+.3f" % (sum(d) / len(d)), "lb": "%+.3f" % lb, "p": "-", "wl": "%d/%d/%d" % (w, l, len(d) - w - l), "result": "보조"}
                    for k in keys:
                        put(row, k, vals.get(k, "-"), None, src)

    if args.dry_run:
        print("-" * 60)
        print("실행 상태:", {r: (s.get("state"), "%s/%s" % (s.get("k"), s.get("n"))) for r, s in status.items()} or "1.1_RS_v9_s2_* 없음(모두 대기 줄)")
        print("끝난 과제군 %d/%d, 바뀔 칸 %d개" % (len(done), len(fams), len(changes)))
        for c_ in changes[:200]:
            print("  ", c_)
        return 0
    if not changes:
        print("바뀐 칸 없음 (끝난 과제군 %d/%d). 파일을 쓰지 않음" % (len(done), len(fams)))
        return 0
    doc.setdefault("filled_seed2", {})
    doc["filled_seed2"] = {"at": rs2.kst_now(), "by": "1.0/dashboard/profile_fill/rs1_s2.py", "families_done": len(done)}
    tmp = args.json + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1); fh.write("\n")
    os.replace(tmp, args.json)
    print("%s: 칸 %d개 바뀜, 끝난 과제군 %d/%d" % (args.json, len(changes), len(done), len(fams)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
