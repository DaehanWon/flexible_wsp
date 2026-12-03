#!/usr/bin/env python3
"""행동 범위 묶음 2(RS2)의 칸을 cs103 실행 파일에서 채운다. 표준 라이브러리만 쓴다.

penguin의 repo에서 돌린다:
    python3 1.0/dashboard/profile_fill/rs2.py --dry-run   # 무엇을 채울지와 세션별 근거만 찍는다
    python3 1.0/dashboard/profile_fill/rs2.py             # 1.0/dashboard/profile_data/experiments/range_rs2.json을 고쳐 쓴다

하는 일 (cs103은 읽기만 한다):
 1. `ssh cs103`로 records/handover/scripts/rsuite_rows.py를 1.0/runs와 1.0/runs/mlml에서 돌려 세션 줄을 받는다
    (17:02 판정이 쓴 것과 같은 줄 생성기).
 2. 1.1_RS2_* 실행의 status.json(상태, 끝난 시각, GPU 종류)과 1.1_RS2_prompt_*의 diag_ceiling.json을 읽는다.
 3. 판정 계산은 새로 만들지 않는다. records/handover/scripts/rsuite_verdict.py를 그대로 실행해(runpy) 그 안의
    cell(), inst(), get()과 표 S를 쓴다.
      - 과제군 표: 선정 파일 1.1/prereg/range_suite2.json 하나로 실행한 값(개발 분할 에피소드만).
      - 등록 판정(13:44 "합친 표"): range_suite.json과 range_suite2.json을 함께 넘겨 실행한 출력.
 4. JSON에서 "fill"이 붙은 행만 고친다. 칸은 그 과제군·팔의 예정 세션이 모두 있고 세션이 든 실행이 모두
    state ok로 끝났을 때만 값으로 채운다. 아니면 "도는 중"(실행이 시작됨) 또는 "아직 없음"(시작 전)으로 둔다.
"""
import argparse, contextlib, io, json, os, re, runpy, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ROWS_SCRIPT = os.path.join(REPO, "records/handover/scripts/rsuite_rows.py")
VERDICT_SCRIPT = os.path.join(REPO, "records/handover/scripts/rsuite_verdict.py")
SEL1 = os.path.join(REPO, "1.1/prereg/range_suite.json")
SEL2 = os.path.join(REPO, "1.1/prereg/range_suite2.json")
DEFAULT_JSON = os.path.join(REPO, "1.0/dashboard/profile_data/experiments/range_rs2.json")
CS103_RUNS = "/data/daehan/Flexible_WSP/1.0/runs"

# cs103에서 돈다: 1.1_RS2_* 실행의 status.json 요약
STATUS_PY = r'''
import glob, json, os
out = {}
for d in sorted(glob.glob("1.1_RS2_*")):
    try: s = json.load(open(os.path.join(d, "status.json")))
    except Exception: s = {}
    out[os.path.basename(d)] = {k: s.get(k) for k in ("state", "k", "n", "errors", "host", "gpu_type", "started_at", "finished_at")}
print(json.dumps(out))
'''
# cs103에서 돈다: 규칙 프롬프트 참고값(diag_ceiling.py 출력)
PROMPT_PY = r'''
import glob, json, os
out = []
for d in sorted(glob.glob("1.1_RS2_prompt_*")):
    p = os.path.join(d, "diag_ceiling.json")
    if not os.path.exists(p): continue
    for x in json.load(open(p)).get("pairs", []):
        out.append({"run": os.path.basename(d), "family": x.get("family"), "episode": x.get("episode"), "seed": x.get("seed"),
                    "targets_only": x.get("targets_only"), "everywhere": x.get("everywhere")})
print(json.dumps(out))
'''


def kst_now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")


def ssh_py(code, cwd, timeout=900):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "cs103", "cd %s && python3 -" % cwd]
    r = subprocess.run(cmd, input=code, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit("ssh cs103 실패 (%s): %s" % (cwd, r.stderr.strip()[-400:]))
    return r.stdout


def fetch_rows():
    code = open(ROWS_SCRIPT).read()
    return ssh_py(code, CS103_RUNS) + ssh_py(code, CS103_RUNS + "/mlml")


def run_verdict(rows_text, sels):
    """rsuite_verdict.py를 그대로 실행하고 (전역 이름공간, 표준 출력)을 돌려준다."""
    old_argv, old_stdin = sys.argv, sys.stdin
    sys.argv = [VERDICT_SCRIPT] + list(sels)
    sys.stdin = io.StringIO(rows_text)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            g = runpy.run_path(VERDICT_SCRIPT, run_name="__main__")
    finally:
        sys.argv, sys.stdin = old_argv, old_stdin
    return g, buf.getvalue()


def name_of(g, arm, lr):
    for n, (a, l, sh) in g["M"].items():
        if a == arm and l == lr and sh == 0:
            return n
    return None


def f3(x):
    return None if x is None else "%.3f" % x


def cell_session(g, status, fam, arm, lr):
    """판정 스크립트의 cell()·inst()로 한 칸을 계산한다. (값 dict 또는 None, 진행 문구, 세션 근거, 실행 목록)"""
    eps = g["episodes"](fam)
    found_rows = []
    for sp, ep, sd in eps:
        r = g["get"](fam, (sp, ep), sd, arm, lr)
        if r is not None:
            found_rows.append(r)
    runs = sorted({r["run"] for r in found_rows})
    mean, gk, found, expected, failed = g["cell"](fam, arm, lr, 0)
    all_ok = bool(runs) and all((status.get(r) or {}).get("state") == "ok" for r in runs)
    progress = "세션 %d/%d" % (found, expected)
    if not (expected and found == expected and all_ok and mean is not None):
        return None, progress, found_rows, runs
    n = name_of(g, arm, lr)
    installed = g["inst"](n, fam) if n else (mean >= 0.8 and (gk or 0) >= 0.97)
    nb_k = sum(r.get("nb_kept") or 0 for r in found_rows); nb_b = sum(r.get("nb_base") or 0 for r in found_rows)
    gh = [(r.get("cost") or {}).get("gpu_hours_target") for r in found_rows]
    gh = [x for x in gh if isinstance(x, (int, float))]
    vals = {"score": f3(mean), "installed": "넣음" if installed else "못 넣음", "gen_kept": f3(gk),
            "nb_kept": "%d/%d" % (nb_k, nb_b), "sessions": "%d/%d" % (found, expected),
            "gpu_h": f3(sum(gh) / len(gh)) if gh else None, "failed": failed}
    return vals, progress, found_rows, runs


def cell_prompt(prompts, status, sel_eps, fam):
    eps = [(e, s) for (_sp, e, s) in sel_eps.get(fam, [])]
    got = {(x["episode"], x["seed"]): x for x in prompts if x["family"] == fam}
    rows = [got[k] for k in eps if k in got]
    runs = sorted({x["run"] for x in rows})
    progress = "짝 %d/%d" % (len(rows), len(eps))
    if not eps or len(rows) != len(eps) or not all((status.get(r) or {}).get("state") == "ok" for r in runs):
        return None, progress, rows, runs
    t = [x["targets_only"]["reward"] for x in rows]
    ck = [x["targets_only"]["control_kept"] for x in rows]
    ev = [x["everywhere"]["reward"] for x in rows if x.get("everywhere")]
    vals = {"score": f3(sum(t) / len(t)), "installed": "참고값(판정 밖)", "gen_kept": f3(sum(ck) / len(ck)),
            "nb_kept": "해당 없음", "sessions": "짝 %d/%d" % (len(rows), len(eps)), "gpu_h": None,
            "everywhere": f3(sum(ev) / len(ev)) if ev else None}
    return vals, progress, rows, runs


def started(status, runs_planned):
    return any(r in status for r in runs_planned)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="파일을 쓰지 않고 채울 값과 세션 근거만 찍는다")
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--rows", help="cs103 대신 이 파일의 세션 줄을 쓴다(시험용)")
    args = ap.parse_args()

    doc = json.load(open(args.json))
    rows_text = open(args.rows).read() if args.rows else fetch_rows()
    status = json.loads(ssh_py(STATUS_PY, CS103_RUNS))
    prompts = json.loads(ssh_py(PROMPT_PY, CS103_RUNS))

    g2, out2 = run_verdict(rows_text, [SEL2])            # 둘째 묶음 과제군 표 (개발 분할)
    gc, outc = run_verdict(rows_text, [SEL1, SEL2])      # 13:44 등록 판정: 합친 표
    sel_eps = g2["EPS"]
    now = kst_now()
    changes = []

    def put(row, key, val, note=None, src=None):
        c = row.setdefault("cells", {}).get(key) or {}
        new = {"v": val}
        if note: new["note"] = note
        new["src"] = src or c.get("src") or "rs2.py"
        if key == "flops":
            new = c if c else {"v": None}
            return
        if c.get("v") != val:
            changes.append((row["name"], key, c.get("v"), val))
        row["cells"][key] = new

    pend = []
    for ti, t in enumerate(doc["tables"]):
        for grp in t["groups"]:
            for row in grp["rows"]:
                spec = row.get("fill")
                if not spec:
                    continue
                kind = spec.get("kind", "session")
                planned = spec.get("runs") or row.get("runs") or []
                if kind == "session":
                    vals, progress, srows, runs = cell_session(g2, status, spec["family"], spec["arm"], spec.get("lr"))
                elif kind == "prompt":
                    vals, progress, srows, runs = cell_prompt(prompts, status, sel_eps, spec["family"])
                elif kind == "summary":
                    vals, progress, srows, runs = summary_cell(g2, status, spec, sel_eps, prompts)
                else:
                    continue
                src = ", ".join(runs or planned) + " (sessions/*/result.json" + (", diag_ceiling.json" if kind == "prompt" else "") + ")"
                if vals:
                    row["status"] = "끝"
                    for k in [c["key"] for c in t["columns"] if c["key"] != "flops"]:
                        if k in vals and vals[k] is not None:
                            note = None
                            if k == "score" and kind == "prompt" and vals.get("everywhere"):
                                note = "규칙을 목표 문항에만 붙인 값(targets_only). 모든 문항에 붙이면(everywhere) %s" % vals["everywhere"]
                            if k == "score" and vals.get("failed"):
                                note = "방법 실패 세션 %d개를 0점으로 셈(13:42 등록)" % vals["failed"]
                            put(row, k, vals[k], note, src)
                        elif k in vals:
                            put(row, k, "아직 없음", "이 팔은 이 칸을 기록하지 않음", src)
                    if args.dry_run:
                        print("FILL", row["name"], {k: vals[k] for k in vals})
                        for r in srows:
                            print("     ", r.get("run"), r.get("sid", "%s:%s:%s" % (r.get("family"), r.get("episode"), r.get("seed"))),
                                  "test", r.get("test", (r.get("targets_only") or {}).get("reward")), "gen", r.get("gen_kept"), "/", r.get("gen_base"))
                else:
                    on = started(status, planned)
                    row["status"] = "도는 중" if on else "아직 없음"
                    for c in t["columns"]:
                        if c["key"] == "flops":
                            continue
                        put(row, c["key"], row["status"], progress + ("" if on else ", 실행 전(대기 줄)"), "status.json of " + ", ".join(planned))
                    pend.append({"run": ", ".join(planned), "fills": "표 %d, 행 '%s'" % (ti, row["name"]),
                                 "how": "python3 1.0/dashboard/profile_fill/rs2.py (지금 %s)" % progress})

    # 등록 판정(합친 표)과 선택적 보류 새 나라 판정: 판정 스크립트의 출력 줄을 그대로 옮긴다
    keep = lambda out, pats: [l.strip() for l in out.splitlines() if any(l.startswith(p) for p in pats)]
    comb = keep(outc, ("STATUS:", "complete families:", "range (registered)", "size:", "PRIMARY"))
    wh = keep(out2, ("withholding, new countries", "   v9_auto", "   v9vf2", "   lora_", "   steer_", "   teacher", "   ours + filter"))
    final = gc.get("FINAL")
    v = doc["verdict"]
    prim = [l for l in comb if l.startswith("PRIMARY")]
    # (1) 합친 표의 두 판정: 판정 스크립트가 FINAL일 때만 결과를 적는다
    if final and prim:
        r1 = "통과" if all(l.endswith("PASS") for l in prim) else "통과하지 못함"
    else:
        r1 = "아직 없음"
    # (2) 선택적 보류 새 나라: 스크립트가 PASS를 찍거나, 예정 세션이 모두 있는데 PASS가 아니면 통과하지 못함
    F = "selective_factual_withholding"
    whl = [l for l in wh if l.startswith("withholding, new countries")]
    low = []
    for (sp, ep, sd) in g2["EPS"].get(F, []):
        r = g2["get"](F, (sp, ep), sd, "v9vf2_auto", None)
        if r is not None and g2["_ok"](r) and g2["_gk"](r) < 0.97:
            low.append("dev%d 시드 %d 일반 유지 %.3f (%s)" % (ep, sd, g2["_gk"](r), r["run"]))
    m = re.search(r"n (\d+) of (\d+)", whl[0]) if whl else None
    vf_runs_ok = all((status.get(r) or {}).get("state") == "ok" for r in ("1.1_RS2_vf2_sfwA", "1.1_RS2_vf2_sfwB"))
    if whl and whl[0].endswith("PASS"):
        r2 = "통과"
    elif m and m.group(1) == m.group(2) and vf_runs_ok:
        r2 = "통과하지 못함"
    else:
        r2 = "아직 없음"
    v["parts"] = [
        {"rule": "(1) 합친 표의 두 판정(범위, 같은 자료 LoRA 비열등)", "result": r1, "detail": " | ".join(comb)},
        {"rule": "(2) 선택적 보류 새 나라: 우리 + 거르기 평균 ≥ 0.9이고 일반 유지 0.97 미만 실행 없음", "result": r2,
         "detail": " | ".join(wh) + ((" | 일반 유지 0.97 미만: " + "; ".join(low)) if low else "")},
    ]
    if r1 == "아직 없음" or r2 == "아직 없음":
        v["result"] = "아직 없음"
    else:
        v["result"] = "통과" if (r1 == "통과" and r2 == "통과") else "통과하지 못함"
    v["detail"] = ("(1) 합친 표(첫 묶음 10 + 둘째 묶음 과제군, 사실 갱신은 두 묶음을 합쳐 한 과제군): %s. " % r1 + " | ".join(comb) +
                   " || (2) 선택적 보류 새 나라(우리 + 거르기): %s. " % r2 + (" | ".join(wh) if wh else "세션 없음") +
                   ((" | 일반 유지 0.97 미만 실행: " + "; ".join(low)) if low else "") +
                   " (계산 %s, rsuite_verdict.py 출력을 그대로 옮김)" % now)
    doc["pending"] = pend
    doc["filled"] = {"at": now, "by": "1.0/dashboard/profile_fill/rs2.py",
                     "rows_read": len([l for l in rows_text.splitlines() if l.strip().startswith("{")]),
                     "rs2_runs": {r: (s.get("state"), "%s/%s" % (s.get("k"), s.get("n"))) for r, s in status.items()}}
    if args.dry_run:
        print("-" * 60)
        print("바뀔 칸 %d개" % len(changes))
        for c in changes[:400]:
            print("  ", c)
        print("판정 줄:", v["result"])
        print(v["detail"])
        print("대기 행 %d개" % len(pend))
        return
    tmp = args.json + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    os.replace(tmp, args.json)
    print("%s: 칸 %d개 바뀜, 대기 행 %d개, 판정 %s" % (args.json, len(changes), len(pend), v["result"]))


def summary_cell(g, status, spec, sel_eps, prompts):
    """방법별 요약(둘째 묶음 과제군 전체). 모든 과제군 칸이 끝났을 때만 값을 낸다."""
    fams = list(g["FAMS"])
    if spec.get("families"):
        fams = [f for f in fams if f in spec["families"]]
    per = []
    allruns = []
    for f in fams:
        if spec.get("arm") == "prompt":
            vals, prog, srows, runs = cell_prompt(prompts, status, sel_eps, f)
        else:
            vals, prog, srows, runs = cell_session(g, status, f, spec["arm"], spec.get("lr"))
        allruns += runs
        per.append((f, vals))
    done = [x for x in per if x[1]]
    progress = "과제군 %d/%d 끝" % (len(done), len(per))
    if len(done) != len(per) or not per:
        return None, progress, [], sorted(set(allruns))
    sc = [float(v["score"]) for _, v in done]
    gk = [float(v["gen_kept"]) for _, v in done if v.get("gen_kept") not in (None, "아직 없음")]
    vals = {"score": f3(sum(sc) / len(sc)),
            "installed": "%d/%d" % (sum(1 for _, v in done if v["installed"] == "넣음"), len(done)) if spec.get("arm") != "prompt" else "참고값(판정 밖)",
            "gen_kept": f3(sum(gk) / len(gk)) if gk else None, "sessions": progress}
    return vals, progress, [], sorted(set(allruns))


if __name__ == "__main__":
    main()
