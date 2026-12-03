#!/usr/bin/env python3
"""1.1 M3p (12-02 05:3x): session_m3.py with PICK = True - the 2B's rule sentence plus the tool's choice of the teacher
instruction among that sentence and the original model's rewrites of it (see session_m3.PICK). Everything else is M3.

  run.py --run-id <id> --job 1.0/tools/session_m3p.py --experiment 1.1_M3p --arm tool --editor <m> --task <t> --episode <e>
         --seed <s> -- --server-run <editor server run> --source <src> --split test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_m3 as M                                                         # noqa: E402

M.PICK = True

if __name__ == "__main__":
    sys.exit(M.S0.main())
