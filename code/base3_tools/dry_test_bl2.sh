#!/bin/bash
# Card BL2: CPU dry test of a BL2 base3 row (COSMOS2B | LTXV) on the login node: the steps of base3_tools/dry_test.sh (BL1) with
# ONE worker process at a time (login-node rule) and OMP_NUM_THREADS=2; step 8 (smoke script, starts 2 workers at once) is left out.
# Test roots under jobs/run_base3/_dry/<ROW>/; the staged queues are not touched.
#   bash base3_tools/dry_test_bl2.sh <ROW> [steps, default "1 2 3 4 5 6 7"]
set -u
source /pscratch/sd/b/bobby/rfr_b/oov2/code/base3_tools/env.sh
export OMP_NUM_THREADS=2
ROW=${1:?row}; STEPS=${2:-1 2 3 4 5 6 7}
case $ROW in COSMOS2B) MOD=base3_cosmos2b ;; LTXV) MOD=base3_ltxv ;; *) echo "unknown row $ROW"; exit 2 ;; esac
NODE=$OO/jobs/base3_node_bl2.sh
T=$OO/jobs/run_base3/_dry/$ROW; mkdir -p $T; cd $OO/code
P() { echo "== $*"; }
on() { [[ " $STEPS " == *" $1 "* ]]; }
R=$T/main
if on 1; then P 1 staging
rm -rf $R; $PY base3_units_bl2.py --row $ROW --root $R --out $R/clips --only-idx 0,1,2,4 | tail -4
mkdir -p $R/queue/tier1/claimed/99999999_deadhost_g0
f=$(ls $R/queue/tier1/todo | head -1); mv $R/queue/tier1/todo/$f $R/queue/tier1/claimed/99999999_deadhost_g0/
echo "fake stale claim: $f"; fi
if on 2; then P 2 node script stand-in, 1 worker
BASE3_FAKE_SMI=1 BASE3_ROOT=$R BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry1 bash $NODE $ROW 60
cat $R/logs/node_dry1.log; a=$(wc -l < $R/logs/fake_smi_dry1.txt); sleep 3; b=$(wc -l < $R/logs/fake_smi_dry1.txt); [ $a -gt 3 ] && [ $a = $b ] && echo "PASS 2s: node script returned and the endless fake sampler ($a ticks) was killed" || echo "FAIL 2s: $a $b"
echo "speed.json: $(cat $R/speed.json | tr -d '\n')"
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
assert not any(e.get('failed') for e in cl), 'failed clips'
print('PASS 2: stale claim requeued, tier4 first, all done, speed.json', json.load(open(R + '/speed.json'))['allowed'])
EOF
fi
if on 3; then P 3 resume
BASE3_ROOT=$R BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry2 bash $NODE $ROW 60; tail -1 $R/logs/node_dry2.log
f=$(ls $R/queue/tier4/done | head -1); mv $R/queue/tier4/done/$f $R/queue/tier4/todo/
BASE3_ROOT=$R BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry3 bash $NODE $ROW 60
grep -h '"clip"' $R/logs/worker_dry3_*.jsonl | grep -q '"skipped": true' && echo "PASS 3: finished clip $f skipped on resume" || echo "FAIL 3"; fi
if on 4; then P 4 speed rule tier4 only
R4=$T/speed; rm -rf $R4; $PY base3_units_bl2.py --row $ROW --root $R4 --out $R4/clips --only-idx 0,1,2,4 > /dev/null
echo '{"allowed": ["tier4"], "first_clip_seconds": 1000, "test": true}' > $R4/speed.json
BASE3_ROOT=$R4 BASE3_DRY=standin BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry4 bash $NODE $ROW 60
n4=$(ls $R4/queue/tier4/todo | wc -l); n2=$(ls $R4/queue/tier2/todo | wc -l); n1=$(ls $R4/queue/tier1/todo | wc -l)
[ $n4 = 0 ] && [ $n2 -gt 0 ] && [ $n1 -gt 0 ] && echo "PASS 4: tier4 done, tier2 $n2 and tier1 $n1 left untouched" || echo "FAIL 4: $n4 $n2 $n1"; fi
if on 5; then P 5 never-ending sampler
R5=$T/forever; rm -rf $R5; $PY base3_units_bl2.py --row $ROW --root $R5 --out $R5/clips --only-idx 0 > /dev/null
t0=$(date +%s); BASE3_PRIOR_S=5 BASE3_ROOT=$R5 BASE3_DRY=forever BASE3_NGPU=1 BASE3_LIVE=1 SLURM_JOB_ID=dry5 bash $NODE $ROW 3
echo "node script returned after $(( $(date +%s) - t0 )) s (wall 3 min, hard end at 30 s)"
grep -q requeue_hard_end $R5/logs/worker_dry5_*.jsonl && [ $(ls $R5/queue/tier4/todo | wc -l) -ge 1 ] && [ -z "$(ls $R5/clips/p*/*/seed*/FAILED 2>/dev/null)" ] && echo "PASS 5a: cut by the hard end, unit back in todo, no FAILED" || echo "FAIL 5a"
$PY $MOD.py worker --root $R5 --tag dry6_login_g0 --dry forever --limit-s 15 --wait-s 0 > $R5/logs/w6.log 2>&1
nf=$(ls $R5/clips/p*/*/seed*/FAILED 2>/dev/null | wc -l)
$PY $MOD.py requeue --root $R5 --failed --live 1
[ $nf -ge 1 ] && [ -z "$(ls $R5/clips/p*/*/seed*/FAILED 2>/dev/null)" ] && [ $(ls $R5/queue/tier4/todo | wc -l) -ge 1 ] && echo "PASS 5b: per-clip limit -> FAILED (timeout); requeue --failed -> todo" || echo "FAIL 5b"; fi
if on 6; then P 6 tiny real pipeline class, units +0 and +2
R6=$T/tiny; rm -rf $R6; $PY base3_units_bl2.py --row $ROW --root $R6 --out $R6/clips --only-idx 0 > /dev/null
$PY $MOD.py worker --root $R6 --tag dry7_login_g0 --dry tiny --wait-s 0 > $R6/w7.log 2>&1
grep -h '"clip"' $R6/logs/*.jsonl | cut -c1-200; nfin=$(ls $R6/clips/p*/*/seed*/FINISHED 2>/dev/null | wc -l)
[ $nfin = 2 ] && [ -z "$(ls $R6/clips/p*/*/seed*/FAILED 2>/dev/null)" ] && echo "PASS 6: tiny pipeline clips finished ($nfin)" || { echo "FAIL 6"; tail -5 $R6/clips/p*/*/seed*/FAILED 2>/dev/null; tail -5 $R6/w7.log; }; fi
if on 7; then P 7 reader on stand-in clips
for p in 0 2; do
  $PY base3_read.py --row $ROW --point $p --clips $R/clips --seeds 0 --outdir-v1 $T/read_v1 --outdir-v2 $T/read_v2 --force --allow-partial | tail -2
done
$PY - $T $R $ROW <<'EOF'
import json, glob, sys
T, R, ROW = sys.argv[1:4]
real = json.load(open('/pscratch/sd/b/bobby/rfr_b/oov2/T3/readout2_real.json'))['pins']
agree = n = 0; hit = []; keys = set()
for f in sorted(glob.glob(T + '/read_v2/base3_%s_p*.json' % ROW)):
    d = json.load(open(f))
    for k, v in d['per_sample'].items():
        s, o = k.rsplit('|', 1)
        if s in real and o in real[s] and real[s][o].get('moved') is not None:
            for x in v:
                n += 1; agree += int(x == int(real[s][o]['moved']))
ref = None
for m in sorted(glob.glob(R + '/clips/p*/*/seed*/meta.json')):
    j = json.load(open(m)); keys.add(frozenset(j))
    t = j['look_end'] + round((j['readout_model_frame'] - j['look_end_model_frame']) * 15.0 / j['model_fps'])
    hit.append(t - j['t_return'])
    print('  +%d %s: look frames used %s at model frames %s, n_frames %d, read frame %d, %dx%d' % (j['point'], j['scene'].split('/')[-1], j['look_frames_used'],
          j.get('look_model_frames_used', list(range(j['look_end_model_frame'] + 1))), j['n_frames'], j['readout_model_frame'], j['width'], j['height']))
cog = glob.glob('/pscratch/sd/b/bobby/rfr_b/oov2/jobs/run_base3/_dry/COGVX5BI2V/main/clips/p0/*/seed0/meta.json')
if cog:
    ck = set(json.load(open(cog[0])))
    print('  meta.json fields missing against a COGVX5BI2V dry clip:', sorted(ck - set().union(*keys)) or 'none')
print('stand-in read-out frame minus t_return (real frames):', sorted(set(hit)), 'over', len(hit), 'clips')
print('PASS 7' if n and agree / n >= 0.95 and set(hit) <= {0} else 'CHECK 7', ': v2 calls on stand-in clips agree with readout2_real.json on %d of %d pin-samples (%.3f)' % (agree, n, agree / max(n, 1)))
EOF
$PY base3_read.py --row $ROW --point 0 --clips $R/clips --seeds 0 --outdir-v1 $T/rr1 --outdir-v2 $T/rr2 > $T/refuse.log 2>&1 && echo "FAIL 7r" || { grep -q "refusing" $T/refuse.log && [ ! -e $T/rr2 ] && echo "PASS 7r: reader refuses a partial tier set without --tiers"; }
fi
