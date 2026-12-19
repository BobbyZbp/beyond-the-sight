"""Card BL1: read out a base3 row (decision.md C20) with read-out v2 (code/readout2.py) and v1 beside it, exactly as reread2.py /
e3_curve.py read do (only the clip trees differ). CPU only.
Per recording (sorted T3/readout_real.json "frames"), pins = sorted readout_real.json "pins"[scene]; reference A = camera A at t_turn
(sm.Cam); per finished clip of the row's seeds (seed order), F = readout_frame.png[..., :3]; moved = not stayed; p = mean over the
clips that returned the pin; K_per_pin = their number; per_sample = the 0/1 calls in seed order.
    python base3_read.py --row ROW --point K [--tiers tier4,tier2] [--clips DIR ...] [--seeds 0,1] [--scenes a,b] [--outdir-v2 T3r2] [--outdir-v1 T3] [--force]
                         [--compare-v1 FILE] [--compare-v2 FILE]
Clip trees: by default ROOT/row.json: reuse[point] if present (VACE14B +0: jobs/run_b14/clips14b), else the row's clip tree; a
(recording, seed) found in two trees is an error. Writes <outdir-v2>/base3_<ROW>_p<k>.json (readout v2) and
<outdir-v1>/base3_<ROW>_p<k>.json (v1), format of T3r2/video_s012_p{k}.json plus row, recordings, recording_list, tiers_complete,
clips_failed. Refuses (writes nothing) unless the recordings read form a union of complete tiers: use --tiers for a speed
rule subset (--allow-partial: tests and smoke only). --compare-*: exit 1 unless p and K_per_pin (and per_sample, if the file has it) equal the given file's.
Run with a clean environment (no RFR_* variables) as the other readers.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base3_lib as L  # noqa: E402

OO = L.OO
E3R = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout'
SRC = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src'


def trees(row, point):
    r = json.loads((Path(L.RUN3) / row / 'row.json').read_text())
    return [r['reuse'][str(point)]] if str(point) in r['reuse'] else [r['out']]


def read_row(clips, point, seeds, scenes):
    sys.path.insert(0, E3R); sys.path.insert(1, SRC)
    from readout_rule import read as read1
    from readout2 import read as read2
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    dev = sorted(rr['frames'])
    res = {v: dict(p={}, per={}, ps={}) for v in ('v1', 'v2')}
    recs, failed = [], []
    keep = ['seed%s' % x for x in seeds]
    for s in (scenes or dev):
        fr = rr['frames'][s]
        pins = sorted(int(k) for k in rr['pins'][s]) if s in rr['pins'] else []
        fins = []
        for sd in keep:
            hit = [Path(c) / ('p%d' % point) / s.replace('/', '__') / sd for c in clips]
            hit_f = [h for h in hit if (h / 'FINISHED').exists()]
            assert len(hit_f) <= 1, ('clip in two trees', s, sd, hit_f)
            fins += hit_f
            failed += [str(h) for h in hit if (h / 'FAILED').exists() and not (h / 'FINISHED').exists()]
        if not fins or not pins:
            continue
        recs.append(s)
        A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
        for v, read in (('v1', read1), ('v2', read2)):
            reads = []
            for d in fins:
                F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
                out, _ = read(F, A, pins)
                reads.append({k: not x['stayed'] for k, x in out.items()})
            for k in pins:
                vv = [r[k] for r in reads if k in r]
                if vv:
                    key = '%s|%d' % (s, k)
                    res[v]['p'][key] = float(np.mean(vv)); res[v]['per'][key] = len(vv); res[v]['ps'][key] = [int(x) for x in vv]
    return res, recs, failed, dev


def compare(d, f):
    b = json.load(open(f))
    keys = set(d['p']) | set(b['p'])
    bad = [k for k in keys if d['p'].get(k) != b['p'].get(k) or d['K_per_pin'].get(k) != b['K_per_pin'].get(k)
           or ('per_sample' in b and d['per_sample'].get(k) != b['per_sample'].get(k))]
    print('COMPARE %s readout %s vs %s: pins %d / %d, differing %d -> %s' % (d['row'], d['readout'], f, len(d['p']), len(b['p']), len(bad),
                                                                         'PASS' if not bad else 'FAIL %s' % sorted(bad)[:5]))
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True); ap.add_argument('--point', type=int, required=True, choices=(0, 2))
    ap.add_argument('--clips', nargs='*', default=None); ap.add_argument('--seeds', default='0,1'); ap.add_argument('--scenes', default='')
    ap.add_argument('--outdir-v2', default=OO + '/T3r2'); ap.add_argument('--outdir-v1', default=OO + '/T3'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--compare-v1', default=''); ap.add_argument('--compare-v2', default='')
    ap.add_argument('--tiers', default='', help='read only recordings of these tiers, e.g. tier4,tier2 (speed rule subset)')
    ap.add_argument('--allow-partial', action='store_true', help='tests / smoke only: accept a recording set that is not a union of complete tiers')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    name = 'base3_%s_p%d.json' % (a.row, a.point)
    dests = {'v2': Path(a.outdir_v2) / name, 'v1': Path(a.outdir_v1) / name}
    for d in dests.values():
        if d.exists() and not a.force:
            sys.exit('refusing to overwrite %s (use --force)' % d)
    clips = a.clips if a.clips else trees(a.row, a.point)
    seeds = a.seeds.split(',')
    scenes = a.scenes.split(',') if a.scenes else None
    if a.tiers:
        dv = L.dev_list(); scenes = [s for i, s in enumerate(dv) if L.tier_of(i) in a.tiers.split(',') and (scenes is None or s in scenes)]
    res, recs, failed, dev = read_row(clips, a.point, seeds, scenes)
    pos = sorted(dev.index(s) for s in recs)
    tiers = [q for q in L.TIERS if all(i in pos for i in range(len(dev)) if L.tier_of(i) == q)]
    union = {i for i in range(len(dev)) if L.tier_of(i) in tiers}
    if set(pos) != union and not a.allow_partial:
        sys.exit('refusing: the finished recordings (%d) are not a union of complete tiers (complete: %s); restrict with --tiers '
                 '(speed rule subset) or wait for the missing clips. Nothing written.' % (len(pos), tiers))
    ok = True
    for v in ('v1', 'v2'):
        r = res[v]
        out = dict(point=a.point, seeds=a.seeds, K_per_pin=r['per'], p=r['p'], clips=[os.path.relpath(c, OO) if c.startswith(OO) else c for c in clips],
                   per_sample=r['ps'], readout=v, row=a.row, recordings=len(recs), recording_list=recs, tiers_complete=tiers,
                   clips_failed=failed)
        dests[v].parent.mkdir(parents=True, exist_ok=True)
        with open(dests[v], 'w') as f:
            json.dump(out, f)
        n = sum(len(x) for x in r['ps'].values()); m = sum(sum(x) for x in r['ps'].values())
        print('base3 read', v, a.row, '+%d' % a.point, 'recordings', len(recs), 'pins', len(r['p']), 'samples read moved %d of %d' % (m, n),
              'K min/max', min(r['per'].values()) if r['per'] else None, max(r['per'].values()) if r['per'] else None,
              'tiers complete', tiers, 'failed clips', len(failed), '->', dests[v])
        cmp_ = a.compare_v1 if v == 'v1' else a.compare_v2
        if cmp_:
            ok = compare(out, cmp_) and ok
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
