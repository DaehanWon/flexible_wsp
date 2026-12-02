#!/usr/bin/env python3
"""1.1 M3p8 (12-02 21:4x): session_m3.py with PICK = True and PROC = "v8" - the 2B's rule sentence through the v8 tool
procedure of run_1_1_auto (run_session's v8_auto write flow: v7_prepare with v8, pick8 strengths, the better of the generated
and the pool edit on dev; see session_m3.PROC), at most MAX_RULES = 3 write_rule calls per session. Everything else is M3.

  run.py --run-id <id> --job 1.0/tools/session_m3p8.py --experiment 1.1_M3p8 --arm tool --editor <m> --task <t> --episode <e>
         --seed <s> -- --server-run <editor server run> --source <src> --split test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_m3 as M                                                         # noqa: E402

M.PICK = True
M.PROC = "v8"
M.MAX_RULES = 3

if __name__ == "__main__":
    sys.exit(M.S0.main())
