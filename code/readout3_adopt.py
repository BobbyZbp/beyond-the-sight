"""Card RO3: adoption test for read-out v3 (decision.md C26a iii, with C26 (b)). Run by a VERIFIER, not by the builder.
Read-out v3 = code/readout3.py with its frozen THRESH. CPU only, one process. Writes only the --out file (new).

    python readout3_adopt.py --labels probes/pr7b/labels_valid_blind.csv [--out reports_w/RO3_adoption.json] [--no-tier0]
                             [--remap-shift] [--no-real]   (Tier 0 renders at +0 only)
Part 1 (blind labels): each label row is joined to (row, point, recording, object) and v3 reads the seed-0 generated return
  frame of that row/point/recording (BASE: jobs/run_video/clips/p<k>/<scene>/seed0; LORA_D: the fold holding it). Join keys:
  CSV columns (case-insensitive) row; point | look | p | k; scene | recording | rec (a full scene name, "scene_00012", or the
  index into the sorted development list); object | object_id | obj | id. Missing columns are parsed from the sheet path
  ("<BASE|LORA_D>[_p<k>]/...scene_<5 digits>..._obj<id>"; point defaults to 0). label in STAYED / MOVED / GONE_ALTERED
  (GONE/ALTERED accepted) / UNSURE. UNSURE is excluded from agreement. --remap-shift turns MOVED labels whose note says
  "global shift" into STAYED (only for the first audit, probes/pr7, whose definition differed; OFF for pr7b).
  Pass iff overall agreement >= .90 AND recall >= .80 for each class with >= 20 labelled sheets (fewer: "low n", not counted).
Part 2 (C26 b): real return frames of all 126 recordings: H = share of truly moved objects not called STAYED >= .74,
  F = share of truly stayed objects not called STAYED <= .04.
Part 3 (C26a iii, depicted truth exact): scene-memory renders at +0 of sampled states (sys/t0/SYS, NAIVE; 4 samples) and of
  ground-truth states (sys/t0/GT): hit rate on objects the rendered state moves (> 2 cm or tilt > 45 deg from the look-end
  pose) >= real H - .05, false-alarm rate on objects it leaves standing <= real F + .03 (checked per row and pooled).
  (C26 c, the G2 rule on GT renders, is code/g2_render_gt.py's rule and is not re-implemented here.)
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
sys.path.insert(1, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(2, B + '/deps/code/released-from-rest/src')
CL = ('STAYED', 'MOVED', 'GONE_ALTERED')


def col(r, *names):
    low = {k.lower().strip(): v for k, v in r.items() if k}
    for n in names:
        if n in low and str(low[n]).strip() != '':
            return str(low[n]).strip()
    return None


def join_key(r, scenes):
    sheet = col(r, 'sheet', 'file', 'path') or ''
    row = col(r, 'row')
    if row is None:
        m = re.search(r'(BASE|LORA_D|LORA)', sheet); row = m.group(1) if m else None
    row = (row or '').strip().upper().replace('LORA-D', 'LORA_D')
    if row == 'LORA':
        row = 'LORA_D'
    assert row in ('BASE', 'LORA_D'), ('row must be BASE or LORA_D', row, sheet)
    pt = col(r, 'point', 'look', 'p', 'k')
    if pt is None:
        m = re.search(r'_p(\d)\b|_p(\d)/', sheet); pt = (m.group(1) or m.group(2)) if m else '0'
    pt = int(str(pt).lstrip('+p'))
    rec = col(r, 'scene', 'recording', 'rec')
    if rec is None:
        m = re.search(r'scene_(\d{5})', sheet); rec = 'scene_' + m.group(1) if m else None
    if rec is not None and rec.isdigit() and len(rec) < 5:
        rec = scenes[int(rec)]
    elif rec is not None:
        m = re.search(r'scene_(\d{5})', rec); rec = [s for s in scenes if s.endswith('scene_' + m.group(1))][0]
    ob = col(r, 'object', 'object_id', 'obj', 'id')
    if ob is None:
        m = re.search(r'obj(\d+)', sheet); ob = m.group(1) if m else None
    return row, pt, rec, int(ob) if ob is not None else None


def frame_path(row, pt, sc):
    s = sc.replace('/', '__')
    if row == 'BASE':
        return Path(OO + '/jobs/run_video/clips/p%d' % pt) / s / 'seed0' / 'readout_frame.png'
    for f in range(5):
        d = Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d/p%d' % (f, f, pt)) / s / 'seed0'
        if (d / 'FINISHED').exists():
            return d / 'readout_frame.png'
    return None


def table(rows):
    M = {l: {c: 0 for c in CL} for l in CL + ('UNSURE',)}
    for lab, cls in rows:
        if lab in M:
            M[lab][cls] += 1
    n = sum(M[l][c] for l in CL for c in CL); ok = sum(M[l][l] for l in CL)
    po = ok / n if n else float('nan')
    pe = sum(sum(M[l].values()) * sum(M[x][l] for x in CL) for l in CL) / n ** 2 if n else float('nan')
    rec = {l: dict(n=sum(M[l].values()), recall=(M[l][l] / sum(M[l].values()) if sum(M[l].values()) else None),
                   low_n=sum(M[l].values()) < 20) for l in CL}
    ok_rec = all(v['recall'] >= .80 for v in rec.values() if not v['low_n'])
    return dict(confusion=M, n=n, agreement=po, kappa=(po - pe) / (1 - pe) if n and pe < 1 else None, recall=rec,
                passed=bool(n and po >= .90 and ok_rec))


def part1(a, R3, g, sm, rr, scenes):
    items = []
    for r in csv.DictReader(open(a.labels if a.labels.startswith('/') else OO + '/' + a.labels)):
        lab = (col(r, 'label') or '').upper().replace('GONE/ALTERED', 'GONE_ALTERED')
        if a.remap_shift and lab == 'MOVED' and 'global shift' in (col(r, 'note') or '').lower():
            lab = 'STAYED'
        items.append((join_key(r, scenes), lab))
    cache, out, missing = {}, [], 0
    for (row, pt, sc, ob), lab in items:
        if (row, pt, sc) not in cache:
            fr = rr['frames'][sc]; pins = sorted(int(k) for k in rr['pins'][sc])
            fp = frame_path(row, pt, sc)
            if fp is None or not fp.exists():
                cache[(row, pt, sc)] = None
            else:
                A = sm.Cam(g.Seq(sc), fr['camera'], fr['t_turn'])
                cache[(row, pt, sc)] = R3.read3(np.array(Image.open(fp))[..., :3], A, pins)[0]
        o = cache[(row, pt, sc)]
        if o is None or ob not in o:
            missing += 1; continue
        out.append(dict(row=row, point=pt, scene=sc, object=ob, label=lab, cls=o[ob]['cls']))
    res = dict(all=table([(x['label'], x['cls']) for x in out]), labels=len(items), joined=len(out), not_read=missing)
    for row in sorted({x['row'] for x in out}):
        for pt in sorted({x['point'] for x in out}):
            sub = [(x['label'], x['cls']) for x in out if x['row'] == row and x['point'] == pt]
            if sub:
                res['%s_p%d' % (row, pt)] = table(sub)
    return res, out


def hf(pairs):
    m = [c for t, c in pairs if t == 1]; s = [c for t, c in pairs if t == 0]
    return dict(n_moved=len(m), n_stayed=len(s), H=float(np.mean([c != 'STAYED' for c in m])) if m else None,
                H_moved_only=float(np.mean([c == 'MOVED' for c in m])) if m else None,
                F=float(np.mean([c != 'STAYED' for c in s])) if s else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True); ap.add_argument('--out', default='')
    ap.add_argument('--remap-shift', action='store_true'); ap.add_argument('--no-tier0', action='store_true')
    ap.add_argument('--no-real', action='store_true')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    assert 'pr7b' not in a.out
    import readout3 as R3
    from readout3_dev import render_truth
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json')); scenes = sorted(rr['frames'])
    rep = dict(thresholds=R3.THRESH, labels_file=a.labels, remap_shift=a.remap_shift)
    rep['part1'], per = part1(a, R3, g, sm, rr, scenes)
    if not (a.no_real and a.no_tier0):
        real, t0 = [], {'GT': [], 'SYS': [], 'NAIVE': []}
        import egb as E
        it0 = E.items_for(0)
        for sc in scenes:
            fr = rr['frames'][sc]; pins = sorted(int(k) for k in rr['pins'][sc]); cam, tr = fr['camera'], int(fr['t_return'])
            seq = g.Seq(sc); A = sm.Cam(seq, cam, fr['t_turn'])
            if not a.no_real:
                o = R3.read3(sm.Cam(seq, cam, tr).rgb, A, pins)[0]
                real += [(rr['pins'][sc][str(k)]['truth'], o[k]['cls']) for k in o if rr['pins'][sc][str(k)].get('truth') is not None]
            if a.no_tier0:
                continue
            z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); frames = [int(f) for f in z['frames']]
            oids = [int(x) for x in z['object_ids']]
            for row in t0:
                if row == 'GT':
                    i1 = frames.index(tr); states = [(z['position'][i1], z['quaternion'][i1], z['valid'][i1])]
                else:
                    f = np.load('%s/p0/%s_K4.npz' % ({'SYS': OO + '/sys/belief2/SYS', 'NAIVE': OO + '/sys/naive'}[row], it0[sc]['item']))
                    states = [(f['position'][s], f['quaternion'][s], np.ones(len(oids), bool)) for s in range(4)]
                for s, (P, Q, V) in enumerate(states):
                    p = Path(OO) / 'sys/t0' / row / 'p0' / ('s%d' % s) / sc.replace('/', '__') / str(cam) / ('%05d.png' % tr)
                    if not p.exists():
                        continue
                    mv, ok = render_truth(sc, P, Q); ok = ok & np.asarray(V, bool)
                    o = R3.read3(np.array(Image.open(p))[..., :3], A, pins)[0]
                    t0[row] += [(float(mv[oids.index(k)]), o[k]['cls']) for k in o if k in oids and ok[oids.index(k)]]
        if not a.no_real:
            rep['part2_real'] = R = hf(real); R['passed'] = bool(R['H'] >= .74 and R['F'] <= .04)
            if not a.no_tier0:
                rep['part3_tier0'] = {}
                for row, pairs in list(t0.items()) + [('pooled_SYS_NAIVE', t0['SYS'] + t0['NAIVE'])]:
                    x = hf(pairs); x['passed'] = bool(x['H'] >= R['H'] - .05 and x['F'] <= R['F'] + .03); rep['part3_tier0'][row] = x
    print(json.dumps({k: v for k, v in rep.items() if k != 'thresholds'}, indent=1, default=str))
    if a.out:
        with open(a.out if a.out.startswith('/') else OO + '/' + a.out, 'x') as f:
            json.dump(dict(rep, per_sheet=per), f, indent=1, default=str)


if __name__ == '__main__':
    main()
