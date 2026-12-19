#!/bin/bash
# Card BL1: CPU dry test of one base3 row on the login node (no GPU, at most 2 worker processes). Test roots under
# jobs/run_base3/_dry/<ROW>/; the staged queues of the real rows are not touched.
#   bash base3_tools/dry_test.sh <ROW>
# 1 staging on dev indices 0,1,2,4 (tier4: 0, 4; tier2: 2; tier1: 1) + a fake stale claim of a dead job;
# 2 node script, stand-in model (real frames on the model time base, full-resolution call path, call arguments bound to the real
#   pipeline signature): stale claim requeued, tier4 before tier2/tier1, speed.json from the first unit, all units done;
# 3 resume: node script again (nothing to do), and a done unit put back in todo is skipped (FINISHED exists);
# 4 speed rule: a root whose speed.json allows tier4 only leaves tier2/tier1 untouched;
# 5 never-ending sampler: (a) cut by the hard end -> unit back to todo, no FAILED; (b) per-clip limit -> FAILED (timeout), then
#   requeue --failed puts it back;
# 6 tiny random-weight pipeline of the real class (tiny mode) on 1 unit;
# 7 reader (v1 + v2) on the stand-in clips; v2 calls compared with T3/readout2_real.json (the stand-in read-out frame is the real
#   frame nearest t_return on the model time base, through the model's resize and its inverse);
# 8 smoke script with the stand-in.
set -u
source /pscratch/sd/b/bobby/rfr_b/oov2/code/base3_tools/env.sh
ROW=${1:?row}
case $ROW in VACE14B) MOD=base3_vace14b ;; WANI2V14B) MOD=base3_wani2v14b ;; COGVX5BI2V) MOD=base3_cogvx5bi2v ;; esac
T=$OO/jobs/run_base3/_dry/$ROW; rm -rf $T; mkdir -p $T; cd $OO/code
P() { echo "== $*"; }
P 1 staging
R=$T/main; $PY base3_units.py --row $ROW --root $R --out $R/clips --only-idx 0,1,2,4 | tail -4
mkdir -p $R/queue/tier1/claimed/99999999_deadhost_g0
f=$(ls $R/queue/tier1/todo | head -1); mv $R/queue/tier1/todo/$f $R/queue/tier1/claimed/99999999_deadhost_g0/
echo "fake stale claim: $f"
P 2 node script stand-in
BASE3_FAKE_SMI=1 BASE3_ROOT=$R BASE3_DRY=standin BASE3_NGPU=2 BASE3_LIVE=1 SLURM_JOB_ID=dry1 bash $OO/jobs/base3_node.sh $ROW 60
cat $R/logs/node_dry1.log; a=$(wc -l < $R/logs/fake_smi_dry1.txt); sleep 3; b=$(wc -l < $R/logs/fake_smi_dry1.txt); [ $a -gt 3 ] && [ $a = $b ] && echo "PASS 2s: node script returned (waited on worker PIDs only) and the endless fake sampler ($a ticks) was killed" || echo "FAIL 2s: $a $b"; echo "speed.json: $(cat $R/speed.json | tr -d '\n')"
$PY - $R <<'EOF'
import json, glob, sys
R = sys.argv[1]
ev = sorted((json.loads(l) for f in glob.glob(R + '/logs/worker_*.jsonl') for l in open(f)), key=lambda e: e['time'])
cl = [e for e in ev if e['event'] == 'clip']
order = [e['tier'] for e in cl]
print('clips', len(cl), 'order', order, 'failed', sum(bool(e.get('failed')) for e in cl))
first_other = min([i for i, t in enumerate(order) if t != 'tier4'] or [len(order)])
assert all(t == 'tier4' for t in order[:first_other]) and 'tier4' not in order[first_other:], 'tier4 not first'
left = sum(len(glob.glob(R + '/queue/%s/todo/*.json' % q)) for q in ('tier4', 'tier2', 'tier1'))
assert left == 0 and not glob.glob(R + '/queue/*/claimed/*/*.json'), 'units left'
print('PASS 2: stale claim requeued, tier4 first, all done, speed.json', json.load(open(R + '/speed.json'))['allowed'])
EOF
P 3 resume
BASE3_ROOT=$R BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry2 bash $OO/jobs/base3_node.sh $ROW 60; tail -1 $R/logs/node_dry2.log
f=$(ls $R/queue/tier4/done | head -1); mv $R/queue/tier4/done/$f $R/queue/tier4/todo/
BASE3_ROOT=$R BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry3 bash $OO/jobs/base3_node.sh $ROW 60
grep -h '"clip"' $R/logs/worker_dry3_*.jsonl | grep -q '"skipped": true' && echo "PASS 3: finished clip $f skipped on resume" || echo "FAIL 3"
P 4 speed rule tier4 only
R4=$T/speed; $PY base3_units.py --row $ROW --root $R4 --out $R4/clips --only-idx 0,1,2,4 > /dev/null
echo '{"allowed": ["tier4"], "first_clip_seconds": 1000, "test": true}' > $R4/speed.json
BASE3_ROOT=$R4 BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry4 bash $OO/jobs/base3_node.sh $ROW 60
n4=$(ls $R4/queue/tier4/todo | wc -l); n2=$(ls $R4/queue/tier2/todo | wc -l); n1=$(ls $R4/queue/tier1/todo | wc -l)
[ $n4 = 0 ] && [ $n2 -gt 0 ] && [ $n1 -gt 0 ] && echo "PASS 4: tier4 done, tier2 $n2 and tier1 $n1 left untouched" || echo "FAIL 4: $n4 $n2 $n1"
P 5 never-ending sampler
R5=$T/forever; $PY base3_units.py --row $ROW --root $R5 --out $R5/clips --only-idx 0 > /dev/null
t0=$(date +%s); BASE3_PRIOR_S=5 BASE3_ROOT=$R5 BASE3_DRY=forever BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry5 bash $OO/jobs/base3_node.sh $ROW 3
echo "node script returned after $(( $(date +%s) - t0 )) s (wall 3 min, hard end at 30 s)"
grep -h requeue_hard_end $R5/logs/worker_dry5_*.jsonl | head -1
grep -q requeue_hard_end $R5/logs/worker_dry5_*.jsonl && [ $(ls $R5/queue/tier4/todo | wc -l) -ge 1 ] && [ -z "$(ls $R5/clips/p*/*/seed*/FAILED 2>/dev/null)" ] && echo "PASS 5a: cut by the hard end, unit back in todo, no FAILED" || echo "FAIL 5a"
t0=$(date +%s); $PY $MOD.py worker --root $R5 --tag dry6_login_g0 --dry forever --limit-s 15 --wait-s 0 > $R5/logs/w6.log 2>&1
echo "worker with --limit-s 15 returned after $(( $(date +%s) - t0 )) s"
nf=$(ls $R5/clips/p*/*/seed*/FAILED 2>/dev/null | wc -l); head -c 200 $(ls $R5/clips/p*/*/seed*/FAILED | head -1); echo
$PY $MOD.py requeue --root $R5 --failed --live 1
[ $nf -ge 1 ] && [ -z "$(ls $R5/clips/p*/*/seed*/FAILED 2>/dev/null)" ] && [ $(ls $R5/queue/tier4/todo | wc -l) -ge 1 ] && echo "PASS 5b: per-clip limit -> FAILED (timeout); requeue --failed -> todo" || echo "FAIL 5b"
P 6 tiny real pipeline class
R6=$T/tiny; $PY base3_units.py --row $ROW --root $R6 --out $R6/clips --only-idx 0 > /dev/null
$PY $MOD.py worker --root $R6 --tag dry7_login_g0 --dry tiny --wait-s 0 > $R6/w7.log 2>&1
grep -h '"clip"' $R6/logs/*.jsonl | head -2; [ -n "$(ls $R6/clips/p*/*/seed*/FINISHED 2>/dev/null)" ] && [ -z "$(ls $R6/clips/p*/*/seed*/FAILED 2>/dev/null)" ] && echo "PASS 6: tiny pipeline clip finished" || echo "FAIL 6"
P 7 reader on stand-in clips
for p in $($PY -c "import json;print(' '.join(str(x) for x in json.load(open('$R/row.json'))['points']))"); do
  $PY base3_read.py --row $ROW --point $p --clips $R/clips --outdir-v1 $T/read_v1 --outdir-v2 $T/read_v2 --force --allow-partial | tail -2
done
$PY - $T $R $ROW <<'EOF'
import json, glob, sys, os
T, R, ROW = sys.argv[1:4]
real = json.load(open('/pscratch/sd/b/bobby/rfr_b/oov2/T3/readout2_real.json'))['pins']
agree = n = 0; frame_hit = []
for f in sorted(glob.glob(T + '/read_v2/base3_%s_p*.json' % ROW)):
    d = json.load(open(f))
    for k, v in d['per_sample'].items():
        s, o = k.rsplit('|', 1)
        if s in real and o in real[s] and real[s][o].get('moved') is not None:
            for x in v:
                n += 1; agree += int(x == int(real[s][o]['moved']))
for m in glob.glob(R + '/clips/p*/*/seed*/meta.json'):
    j = json.load(open(m))
    ri, i0 = j['readout_model_frame'], (len(j['real_frames_used']) - 1 if 'real_frames_used' in j else 0)
    fps = j.get('model_fps', 16.0)
    t = j['look_end'] + round((ri - i0) * 15.0 / fps)
    frame_hit.append(t - j['t_return'])
print('stand-in read-out frame minus t_return (real frames):', sorted(set(frame_hit)), 'over', len(frame_hit), 'clips')
print('PASS 7' if n and agree / n >= 0.95 else 'CHECK 7', ': v2 calls on stand-in clips agree with readout2_real.json on %d of %d pin-samples (%.3f)' % (agree, n, agree / max(n, 1)))
EOF
P 8 smoke script stand-in
R8=$T/smoke_root; $PY base3_units.py --row $ROW --root $R8 --out $R8/clips --only-idx 0,1,2,4 > /dev/null
BASE3_FAKE_SMI=1 BASE3_ROOT=$R8 BASE3_DRY=standin BASE3_SMOKE=$T/smoke SLURM_JOB_ID=dry8 bash $OO/jobs/base3_smoke.sh $ROW 2>&1 | tail -16
echo "smoke exit ${PIPESTATUS[0]}"; a=$(wc -l < $T/smoke/logs/fake_smi.txt); sleep 3; b=$(wc -l < $T/smoke/logs/fake_smi.txt); [ $a -gt 3 ] && [ $a = $b ] && echo "PASS 8s: smoke returned and the endless fake sampler ($a ticks) was killed" || echo "FAIL 8s: $a $b"
$PY base3_read.py --row $ROW --point $($PY -c "import json;print(json.load(open('$R/row.json'))['points'][0])") --clips $R/clips --outdir-v1 $T/rr1 --outdir-v2 $T/rr2 > $T/refuse.log 2>&1 && echo "FAIL 7r" || { grep -q "refusing" $T/refuse.log && [ ! -e $T/rr2 ] && echo "PASS 7r: reader refuses a partial tier set without --tiers"; }
B4=$(ls $R/clips/p*/ -d | head -1); $PY base3_read.py --row $ROW --point $($PY -c "import json;print(json.load(open('$R/row.json'))['points'][0])") --clips $R/clips --tiers tier4 --scenes $($PY -c "import sys;sys.path.insert(0,'.');import base3_lib as L;d=L.dev_list();print(','.join([d[0],d[4]]))") --outdir-v1 $T/rr1 --outdir-v2 $T/rr2 --allow-partial | tail -1
