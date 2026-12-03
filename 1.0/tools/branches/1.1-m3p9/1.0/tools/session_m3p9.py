#!/usr/bin/env python3
"""1.1 M3p9 (12-02 21:4x): session_m3.py with PICK = True and PROC = "v9" - the 2B's rule sentence through the v9 tool
procedure of run_1_1_auto (run_session's v9_auto write flow: v7_prepare with v8 and v9, the subject's control share, the pool
edit only under POOL_RESCUE, pick9 strengths, the better candidate on dev; see session_m3.PROC), at most MAX_RULES = 3
write_rule calls per session. Everything else is M3.

  run.py --run-id <id> --job 1.0/tools/session_m3p9.py --experiment 1.1_M3p9 --arm tool --editor <m> --task <t> --episode <e>
         --seed <s> -- --server-run <editor server run> --source <src> --split test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_m3 as M                                                         # noqa: E402

M.PICK = True
M.PROC = "v9"
M.MAX_RULES = 3

if __name__ == "__main__":
    sys.exit(M.S0.main())
