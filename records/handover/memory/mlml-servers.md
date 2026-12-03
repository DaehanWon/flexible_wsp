---
name: mlml-servers
description: "MLML lab GPU servers (hinton, bengio, lecun) given as extra GPUs on 2026-11-28 — Slurm only, 4 GPUs total, strict lab rules; do not connect until the user says the passwords are in place"
metadata:
  node_type: memory
  type: reference
  originSessionId: d84b88b2-1b7f-4bf6-8733-6e36468acbb1
  modified: 2026-11-30T16:19:45.777Z
---

Extra GPU servers the user handed over on 2026-11-28 (about 20:43 KST) by pasting "MLML SERVER HANDOVER" (written 2026-11-12). The readable rules are in `CREDENTIAL/CANREAD/MLML.md` (under `Introduction_LLM/`, written by another agent the same day); a helper for another project exists at `toy-neo/scripts/mlml.sh`. Read that rules file before any use; it is the source, this note is a pointer.

- Servers with an account (user `daehan`, port 22): hinton 143.248.135.29 (RTX 3090 24 GB × 8), bengio 143.248.135.34 (A6000 48 GB × 8), lecun (3090 × 8, IP not yet known). No account elsewhere: never try other servers.
- Password files `CREDENTIAL/DONOTREAD/MLML_HINTON|BENGIO|LECUN`: never read or print; `sshpass -f` only ([[cs103-rules]] has the same pattern).
- **State on 2026-11-28 20:45: the user said "내가 아직 비밀번호를 안 줬거든? 그래서 좀 기다려 … 일단은 읽기만 해놔" and "슬럼 … 규칙 정말 엄격하게 제대로 지켜야 돼". Do not connect until the user says the passwords are in place.** I had already fired one connection command when that message arrived; a shell word-splitting mistake sent it to the Mac itself, nothing reached the lab servers.
- Hard rules (from the rules file): GPU only through Slurm jobs (`sbatch --partition=gpu_jobs --gres=gpu:n --mem … --requeue`), never by picking a GPU with `CUDA_VISIBLE_DEVICES`; at most 4 GPUs in use across all three servers; never touch other people's jobs; no system-memory OOM (it has rebooted a whole server) and no GPU OOM; no new job when power pressure is over 100%; no sudo or server settings; CPU-only work runs in the shell, not as a Slurm job; do not use `/data` (shared NFS, 99% full), keep everything under `/work/daehan`; no large rsync; first action on each server is reading `/etc/slurm/templates/gpu-agent-guide.md` and running `mlml-slurm-skill`; problems are reported to the user, never posted to Slack by an agent.

- **Update 2026-11-29 16:1x:** the user pasted the lab's usage note again (initial password = user id, change with `passwd` per server; spaces /home/<id> and /work/<id> per server, /data/<id> shared — copy data from /data to the experiment server's /home or /work before use, never read /data directly in experiments; GPU only via Slurm; agents must read /etc/slurm/templates/gpu-agent-guide.md) and said: "이거 꼭 참고해서 하고, 크리티컬 액션 하지 말고 무조건 슬럼 … 좀 이따가 이제 비번 줄 텐데". Still wait for the password before connecting; do not change passwords myself (scripts use stored password files I cannot read).

- **HARD 2026-12-01 01:3x (user): "MLML에서 라쿤은 사용하지마" — never use lecun.** Use bengio (hinton only if needed); scripts refuse lecun.

**How to apply:** when the user gives the go-ahead, connect read-only first (guide, queue, disk), then set up under `/work/daehan`, then submit small jobs and measure memory before scaling ([[oom-zero-tolerance]]). Quote server lists inside `for` loops with explicit arrays or separate commands; zsh does not split unquoted variables.
