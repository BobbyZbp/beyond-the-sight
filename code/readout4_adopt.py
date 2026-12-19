"""Card RO4: adoption test for read-out v4, decision.md C26b (1)-(3) unchanged, pooled (C32 c). Run by a VERIFIER on the new
blind labels. Read-out v4 = code/readout4.py with its frozen THRESH; v3 (code/readout3.py) and v2 (code/readout2.py) are read
from the same frames and reported beside. CPU only, one process. Writes only the --out file (new; refused under probes/).

    python readout4_adopt.py --labels LABELS.csv [--out reports_w/RO4_adoption.json] [--no-real] [--no-tier0] [--no-g2]

Part 1, C26b (1), blind labels. Each label row is joined to (row, point, recording, object) exactly as code/readout3_adopt.py
  does (columns row; point | look | p | k; scene | recording | rec; object | object_id | obj | id; otherwise parsed from the sheet
  path), and v4 / v3 / v2 read the seed-0 generated return frame of that row and point (BASE: jobs/run_video/clips/p<k>/<scene>/
  seed0; LORA_D: the fold holding it) against the t_turn real reference. Labels STAYED / MOVED / GONE_ALTERED (GONE/ALTERED
  accepted); UNSURE sheets are left out. BINARY split STAYED vs NOT-STAYED (= MOVED or GONE_ALTERED; v2: not "stayed").
  Pooled: PASS iff agreement >= .90 AND Cohen's kappa >= .60 AND recall STAYED >= .80 AND recall NOT-STAYED >= .80.
  Reported beside, not used to pass: each row (BASE, LORA_D), each row x point, each point; a cell with fewer than 20
  NOT-STAYED sheets is marked low_n. The three-class table (labels x v4 classes; and v3's) is reported, descriptive only.
Part 2, C26b (3) / C26 (b): real return frames of all 126 recordings (truth = T3/readout_real.json "truth"): H = share of truly
  moved objects not STAYED >= .74, F = share of truly stayed objects not STAYED <= .04.
Part 3, C26b (2): scene-memory renders at +0 of ground-truth states (sys/t0/GT) and sampled states (sys/t0/SYS, NAIVE;
  4 samples): hit = not STAYED on objects the rendered state moves (> 2 cm or tilt > 45 deg from the look-end pose) >= real H -
  .05; false alarm = not STAYED on objects it leaves standing <= real F + .03 (each row and pooled SYS+NAIVE).
Part 4, C26 (c), G2 rule under v4: the 10 G2 recordings (g2_render_gt.sample(); renders g2/<scene>/render_return.png), truth =
  T2/scores/pins_p8.json FROZEN outcome, objects with valid labels; agreement with truth of v4's call (not STAYED) on the
  render minus on the real return frame; PASS iff |difference| <= .05 (reread2.reread_g2's computation with v4's call).
"""
import argparse
import csv
import json
import os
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


def binary_table(y, p):
    """y, p: bool arrays, True = NOT-STAYED (label, call)."""
    y = np.asarray(y, bool); p = np.asarray(p, bool); n = len(y)
    if n == 0:
        return dict(n=0)
    po = float((y == p).mean())
    pe = float(y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean()))
    kap = (po - pe) / (1 - pe) if pe < 1 else None
    rS = float((~p[~y]).mean()) if (~y).any() else None
    rN = float(p[y].mean()) if y.any() else None
    return dict(n=n, n_STAYED=int((~y).sum()), n_NOT_STAYED=int(y.sum()), agreement=po, kappa=kap, recall_STAYED=rS,
                recall_NOT_STAYED=rN, STAYED_called_NOT=int((p & ~y).sum()), NOT_called_STAYED=int((~p & y).sum()),
                low_n=bool(y.sum() < 20),
                conditions_met=bool(kap is not None and rS is not None and rN is not None and po >= .90 and kap >= .60
                                    and rS >= .80 and rN >= .80))


def three(rows, key):
    M = {l: {c: 0 for c in CL} for l in CL}
    for x in rows:
        M[x['label']][x[key]] += 1
    n = sum(M[l][c] for l in CL for c in CL); ok = sum(M[l][l] for l in CL)
    po = ok / n if n else None
    pe = sum(sum(M[l].values()) * sum(M[x][l] for x in CL) for l in CL) / n ** 2 if n else None
    return dict(confusion=M, n=n, agreement=po, kappa=(po - pe) / (1 - pe) if n and pe < 1 else None,
                recall={l: (M[l][l] / sum(M[l].values()) if sum(M[l].values()) else None) for l in CL})


def part1(a, R4, R3, read2, g, sm, rr, scenes):
    from readout3_adopt import col, join_key, frame_path
    items = []
    for r in csv.DictReader(open(a.labels if a.labels.startswith('/') else OO + '/' + a.labels)):
        lab = (col(r, 'label') or '').upper().replace('GONE/ALTERED', 'GONE_ALTERED')
        items.append((join_key(r, scenes), lab))
    cache, out, missing, unsure = {}, [], 0, 0
    for (row, pt, sc, ob), lab in items:
        if lab not in CL:
            unsure += 1; continue
        if (row, pt, sc) not in cache:
            fr = rr['frames'][sc]; pins = sorted(int(k) for k in rr['pins'][sc])
            fp = frame_path(row, pt, sc)
            if fp is None or not fp.exists():
                cache[(row, pt, sc)] = None
            else:
                A = sm.Cam(g.Seq(sc), fr['camera'], fr['t_turn']); F = np.array(Image.open(fp))[..., :3]
                cache[(row, pt, sc)] = (R4.read4(F, A, pins)[0], R3.read3(F, A, pins)[0], read2(F, A, pins)[0])
        o = cache[(row, pt, sc)]
        if o is None or ob not in o[0]:
            missing += 1; continue
        x = dict(row=row, point=pt, scene=sc, object=ob, label=lab, v4=o[0][ob]['cls'],
                 v3=o[1][ob]['cls'] if ob in o[1] else None, v2_not_stayed=(not o[2][ob]['stayed']) if ob in o[2] else None)
        x['v4_numbers'] = {k: o[0][ob][k] for k in ('s0', 's_best', 'dn', 'dxw_top', 's0_top', 'occ0', 'tab')}
        out.append(x)
    res = dict(labels=len(items), unsure_left_out=unsure, joined=len(out), not_read=missing)
    subsets = [('pooled', lambda x: True)]
    for row in ('BASE', 'LORA_D'):
        subsets.append((row, lambda x, row=row: x['row'] == row))
    for pt in sorted({x['point'] for x in out}):
        subsets.append(('p%d' % pt, lambda x, pt=pt: x['point'] == pt))
        for row in ('BASE', 'LORA_D'):
            subsets.append(('%s_p%d' % (row, pt), lambda x, row=row, pt=pt: x['row'] == row and x['point'] == pt))
    for name, sel in subsets:
        sub = [x for x in out if sel(x)]
        if not sub:
            continue
        y = [x['label'] != 'STAYED' for x in sub]
        res['binary_' + name] = dict(
            v4=binary_table(y, [x['v4'] != 'STAYED' for x in sub]),
            v3=binary_table([yy for yy, x in zip(y, sub) if x['v3'] is not None], [x['v3'] != 'STAYED' for x in sub if x['v3'] is not None]),
            v2=binary_table([yy for yy, x in zip(y, sub) if x['v2_not_stayed'] is not None],
                            [x['v2_not_stayed'] for x in sub if x['v2_not_stayed'] is not None]))
    res['three_class_v4'] = three(out, 'v4')
    res['three_class_v3'] = three([x for x in out if x['v3'] is not None], 'v3')
    res['C26b_1_pooled_v4_passed'] = res.get('binary_pooled', {}).get('v4', {}).get('conditions_met', False)
    return res, out


def hf(pairs):
    m = [c for t, c in pairs if t == 1]; s = [c for t, c in pairs if t == 0]
    return dict(n_moved=len(m), n_stayed=len(s), H=float(np.mean([c != 'STAYED' for c in m])) if m else None,
                H_moved_only=float(np.mean([c == 'MOVED' for c in m])) if m else None,
                F=float(np.mean([c != 'STAYED' for c in s])) if s else None)


def g2(R4, g, sm, rr):
    from g2_render_gt import sample, short, labels, G2
    pins = json.load(open(OO + '/T2/scores/pins_p8.json'))['pins']
    truth = {(p['scene'], int(p['object'])): float(p['outcome']) for p in pins if p['method'] == 'FROZEN'}
    rows, skipped = [], {}
    for sc in sample():
        f = Path(G2) / short(sc) / 'render_return.png'
        if not f.exists():
            skipped[sc] = 'not rendered'; continue
        fr = rr['frames'][sc]; ids = sorted(int(k) for k in rr['pins'][sc])
        seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn']); Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
        o_r = R4.read4(np.array(Image.open(f))[..., :3], A, ids)[0]; o_real = R4.read4(Rf.rgb, A, ids)[0]
        frames, oids, P, Q, V = labels(sc); i0, i1 = frames.index(fr['t_turn']), frames.index(fr['t_return'])
        for k in ids:
            vk = bool(V[i0, oids.index(k)] and V[i1, oids.index(k)]) if k in oids else False
            if truth.get((sc, k)) is None or k not in o_r or k not in o_real or not vk:
                continue
            rows.append((truth[(sc, k)], int(o_real[k]['cls'] != 'STAYED'), int(o_r[k]['cls'] != 'STAYED')))
    a_real = float(np.mean([t == c for t, c, _ in rows])); a_rend = float(np.mean([t == c for t, _, c in rows]))
    return dict(scenes=len(sample()) - len(skipped), objects=len(rows), agree_truth_real=a_real, agree_truth_render=a_rend,
                diff=a_rend - a_real, passed=bool(len(sample()) - len(skipped) >= 10 and abs(a_rend - a_real) <= .05), skipped=skipped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True); ap.add_argument('--out', default='')
    ap.add_argument('--no-tier0', action='store_true'); ap.add_argument('--no-real', action='store_true')
    ap.add_argument('--no-g2', action='store_true')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    if a.out:
        op = a.out if a.out.startswith('/') else OO + '/' + a.out
        assert '/probes/' not in op and not os.path.exists(op), ('refusing --out', op)
    import readout4 as R4
    import readout3 as R3
    from readout2 import read as read2
    from readout3_dev import render_truth
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json')); scenes = sorted(rr['frames'])
    rep = dict(readout='v4', thresholds=R4.THRESH, labels_file=a.labels)
    rep['part1'], per = part1(a, R4, R3, read2, g, sm, rr, scenes)
    if not (a.no_real and a.no_tier0):
        real, t0 = [], {'GT': [], 'SYS': [], 'NAIVE': []}
        import egb as E
        it0 = E.items_for(0)
        for sc in scenes:
            fr = rr['frames'][sc]; pins = sorted(int(k) for k in rr['pins'][sc]); cam, tr = fr['camera'], int(fr['t_return'])
            seq = g.Seq(sc); A = sm.Cam(seq, cam, fr['t_turn'])
            if not a.no_real:
                o = R4.read4(sm.Cam(seq, cam, tr).rgb, A, pins)[0]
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
                    o = R4.read4(np.array(Image.open(p))[..., :3], A, pins)[0]
                    t0[row] += [(float(mv[oids.index(k)]), o[k]['cls']) for k in o if k in oids and ok[oids.index(k)]]
        if not a.no_real:
            rep['part2_real'] = R = hf(real); R['passed'] = bool(R['H'] >= .74 and R['F'] <= .04)
            if not a.no_tier0:
                rep['part3_renders'] = {}
                for row, pairs in list(t0.items()) + [('pooled_SYS_NAIVE', t0['SYS'] + t0['NAIVE'])]:
                    x = hf(pairs); x['passed'] = bool(x['H'] >= R['H'] - .05 and x['F'] <= R['F'] + .03); rep['part3_renders'][row] = x
    if not a.no_g2:
        rep['part4_g2'] = g2(R4, g, sm, rr)
    short_rep = {k: v for k, v in rep.items() if k != 'thresholds'}
    print(json.dumps(short_rep, indent=1, default=str))
    p1 = rep['part1'].get('binary_pooled', {})
    for who in ('v4', 'v3', 'v2'):
        t = p1.get(who, {})
        if t.get('n'):
            print('%s pooled binary: n %d (NOT-STAYED %d) agreement %.3f kappa %.3f recall STAYED %.3f NOT-STAYED %.3f -> %s' % (
                who, t['n'], t['n_NOT_STAYED'], t['agreement'], t['kappa'], t['recall_STAYED'], t['recall_NOT_STAYED'],
                'C26b(1) conditions MET' if t['conditions_met'] else 'C26b(1) conditions NOT MET'))
    if a.out:
        with open(op, 'x') as f:
            json.dump(dict(rep, per_sheet=per), f, indent=1, default=str)


if __name__ == '__main__':
    main()
