#!/bin/bash
# runs once the EGB build log says ALL_DONE: score rows, joint scores, decisions, robustness, fig1, decision.md (CPU, one process)
cd /pscratch/sd/b/bobby/rfr_b/oov2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/pscratch/sd/b/bobby/rfr_b/env/rfr/bin/python
# done = every (row, seed, point) has its _egb_log.json (written at the end of each seed), or a loop failed
need() { n=0; for r in EGB-T EGB-L; do for s in 0 1 2; do for p in 0 2 8; do [ -e T2/egb/${r}_s$s/p$p/_egb_log.json ] && n=$((n+1)); done; done; done; echo $n; }
until [ "$(need)" -eq 18 ] || grep -q -E "FAILED|Traceback" logs/egb_build*.log; do sleep 20; done
grep -E "FAILED|Traceback" logs/egb_build*.log && { echo "EGB BUILD HAD FAILURES"; exit 1; }
$PY code/score.py pins && $PY code/score.py joint && $PY code/score.py decide > logs/decide.log 2>&1 && $PY code/robust.py && $PY code/fig1.py && $PY -I code/write_decision.py && echo AFTER_EGB_OK || echo AFTER_EGB_FAILED
