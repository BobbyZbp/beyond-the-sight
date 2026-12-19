#!/bin/bash
# Copy oov2 (results, code, reports; no sample npz, no TEST, no secrets) to the project CFS folder
# (group m4999, read-only for the group). Re-runnable: rsync updates changed files and never deletes on the target.
#   bash handoff_sync.sh            (login node, light I/O)
# No Slurm command here (A4).
set -eu
SRC=/pscratch/sd/b/bobby/rfr_b/oov2/
TOP=/global/cfs/cdirs/m4999/rfr_oov2_handoff
DST=$TOP/oov2/
mkdir -p "$DST"
chmod 2750 "$TOP" "$DST"
rsync -rlt --chmod=Dg+rxs,Dg-w,Do-rwx,Fg+r,Fg-w,Fo-rwx \
  --exclude='*.npz' --exclude='*.pt' --exclude='*.pth' --exclude='*.safetensors' --exclude='__pycache__/' \
  --exclude='T1/runs_u/' --exclude='T1/_quick*/' --exclude='sealed/' --exclude='jobs/_dry*/' --exclude='T2/_discarded/' --exclude='T2/egb_quick/' --exclude='jobs/_dry/' --exclude='jobs/_drynode/clips/' --exclude='jobs/_drynode/queue/' \
  --exclude='.env' --exclude='*token*' --exclude='*.pem' --exclude='id_rsa*' --exclude='.netrc' --exclude='*wandb*' --exclude='*credential*' \
  --exclude='*/test/*' --exclude='*__test__*' \
  "$SRC" "$DST"
# a secret-looking line in the copied text makes this script fail loudly (only file names are printed, never the line)
# (a value assigned to a key-like name, or a Hugging Face token; prose that merely names the words is not a hit)
HITS=$(grep -rnIiE '(api_?key|secret|password|passwd|token)["'"'"']?[[:space:]]*[:=][[:space:]]*["'"'"']?[A-Za-z0-9_/+.-]{12,}|hf_[A-Za-z0-9]{30,}' "$DST" 2>/dev/null | grep -vE '[:=][[:space:]]*self\.' | cut -d: -f1 | sort -u | grep -v 'code/handoff_sync.sh$' || true)
if [ -n "$HITS" ]; then echo "SECRET-PATTERN HITS in:"; echo "$HITS"; exit 3; fi
# nothing from TEST: no path with a test recording
TH=$(grep -rlIE 'bowling/test/|bowling__test__' "$DST" 2>/dev/null | grep -v -E 'TEST_PLAN.md|TRANSFER.md|STATE.md|DAILY/|report/|decision.md|code/' || true)
if [ -n "$TH" ]; then echo "TEST-PATH HITS in:"; echo "$TH"; exit 4; fi
date '+%F %T %Z' > "$TOP/LAST_SYNC"; chmod 0640 "$TOP/LAST_SYNC"
echo "synced to $DST: $(du -sh --apparent-size "$DST" | cut -f1)"
