#!/bin/bash
# After video and T1 results arrive (login node, CPU, single-threaded): read the clips, score every row, decide, rewrite
# decision.md and the tables, sync the CFS copy. Safe to run again at every check-in. No Slurm command here (A4).
#   bash after_video.sh
# Video rows are scored only when complete (G0d analogue): VIDEO at point k needs all 126 recordings x seeds 0-3 FINISHED;
# VIDEO-K8 (+8 only, robustness) needs seeds 0-7. Points +8, +0 and +2 (CORRECTION 3 queue).
# VACE-14B (+0, every fourth of the sorted 126, seeds 0-1; robustness only) is read when its 32 recordings are done, or when
# STOP14B fired and no 14B unit is left in the queue; it is compared with 1.3B seeds 0-1 on the same pins (code/video14b.py). T1 rows enter when T1/rows/<M>/p8/COMPLETE exists (written by the riders).
set -u
OO=/pscratch/sd/b/bobby/rfr_b/oov2
cd $OO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0:/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src
PY=/pscratch/sd/b/bobby/rfr_b/env/rfr/bin/python
CL=$OO/jobs/run_video/clips
LOG=$OO/logs/after_video.log
echo "== $(TZ=America/New_York date '+%F %H:%M %Z')" >> $LOG
n_fin() { # point seeds(space list) -> number of recordings with all those seeds finished
  $PY -I - "$CL/p$1" $2 <<'EOF'
import os, sys
base, seeds = sys.argv[1], sys.argv[2:]
n = 0
if os.path.isdir(base):
    for sc in os.listdir(base):
        if all(os.path.exists(os.path.join(base, sc, 'seed%s' % s, 'FINISHED')) for s in seeds):
            n += 1
print(n)
EOF
}
changed=0
for p in 8 0 2; do
  n=$(n_fin $p "0 1 2 3")
  echo "point +$p: $n of 126 recordings have seeds 0-3" >> $LOG
  if [ "$n" -eq 126 ] && [ ! -e $OO/T3/video_p$p.json ]; then
    $PY code/e3_curve.py read --point $p --out $CL --seeds 0,1,2,3 >> $LOG 2>&1 && changed=1
  fi
done
n8=$(n_fin 8 "0 1 2 3 4 5 6 7")
echo "point +8: $n8 of 126 recordings have seeds 0-7" >> $LOG
if [ "$n8" -eq 126 ] && [ ! -e $OO/T3/video_k8_p8.json ]; then
  $PY code/e3_curve.py read --point 8 --out $CL --seeds 0,1,2,3,4,5,6,7 --dest $OO/T3/video_k8_p8.json >> $LOG 2>&1 && changed=1
fi
C14=$OO/jobs/run_video/clips14b; Q=$OO/jobs/run_video/queue/main
n14=$(CL=$C14 n_fin 0 "0 1")
left14=$(ls $Q/todo $Q/claimed/* 2>/dev/null | grep -c w14b)
echo "14B +0: $n14 of 32 recordings have seeds 0-1; 14B units left in queue $left14; STOP14B $([ -e $OO/jobs/run_video/STOP14B ] && echo yes || echo no)" >> $LOG
if [ ! -e $OO/T3/video14b_p0.json ] && { [ "$n14" -eq 32 ] || { [ -e $OO/jobs/run_video/STOP14B ] && [ "$left14" -eq 0 ] && [ "$n14" -gt 0 ]; }; } \
   && [ "$(n_fin 0 "0 1")" -eq 126 ]; then
  $PY code/e3_curve.py read --point 0 --out $C14 --seeds 0,1 --dest $OO/T3/video14b_p0.json >> $LOG 2>&1 \
    && $PY code/e3_curve.py read --point 0 --out $CL --seeds 0,1 --dest $OO/T3/video13b_s01_p0.json >> $LOG 2>&1 \
    && $PY -I code/video14b.py >> $LOG 2>&1 && echo "14B row read (tables/video14b.csv)" >> $LOG
fi
CG=$OO/jobs/run_video/clips_gvid      # METHOD_RULES M3 (GVID): scored when +8 and +0 have all 126 recordings x seeds 0-1, gated and plain
ng8=$(CL=$CG n_fin 8 "0 1"); ng0=$(CL=$CG n_fin 0 "0 1")
echo "GVID: +8 $ng8, +0 $ng0 of 126 recordings have seeds 0-1" >> $LOG
if [ ! -e $OO/T3/gvid_p0.json ] && [ "$ng8" -eq 126 ] && [ "$ng0" -eq 126 ] && [ "$(n_fin 8 "0 1")" -eq 126 ] && [ "$(n_fin 0 "0 1")" -eq 126 ]; then
  $PY code/e3_curve.py read --point 8 --out $CG --seeds 0,1 --dest $OO/T3/gvid_p8.json >> $LOG 2>&1 \
    && $PY code/e3_curve.py read --point 0 --out $CG --seeds 0,1 --dest $OO/T3/gvid_p0.json >> $LOG 2>&1 \
    && $PY code/e3_curve.py read --point 8 --out $CL --seeds 0,1 --dest $OO/T3/video_s01_p8.json >> $LOG 2>&1 \
    && $PY code/e3_curve.py read --point 0 --out $CL --seeds 0,1 --dest $OO/T3/video_s01_p0.json >> $LOG 2>&1 \
    && changed=1 && echo "GVID rows read" >> $LOG
fi
for M in A0N4000 A0FIX A0FPS16 A0FPS20; do
  if [ -e $OO/T1/rows/$M/p8/COMPLETE ] && ! grep -q "\"$M\"" $OO/T2/scores/pins_p8.json; then changed=1; echo "T1 row $M complete" >> $LOG; fi
done
if [ $changed -eq 1 ]; then
  $PY code/score.py pins >> $LOG 2>&1 && $PY code/score.py decide > $OO/logs/decide.log 2>&1 && $PY code/robust.py >> $LOG 2>&1 \
    && $PY code/fig1.py >> $LOG 2>&1 && $PY code/fig3.py >> $LOG 2>&1 && $PY code/fig2.py >> $LOG 2>&1 && $PY -I code/rank_reversal.py >> $LOG 2>&1 && $PY -I code/joint_table.py >> $LOG 2>&1 && $PY -I code/main_table.py >> $LOG 2>&1 && $PY -I code/video_vs_readout.py >> $LOG 2>&1 && $PY -I code/gvid.py >> $LOG 2>&1 && $PY -I code/write_decision.py >> $LOG 2>&1 \
    && echo "AFTER_VIDEO_OK scored" >> $LOG || echo "AFTER_VIDEO_FAILED (see above)" >> $LOG
else
  echo "nothing new to score" >> $LOG
fi
bash $OO/code/handoff_sync.sh >> $LOG 2>&1 || echo "HANDOFF SYNC FAILED" >> $LOG
tail -n 12 $LOG
