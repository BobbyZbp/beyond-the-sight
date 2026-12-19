"""Card RO3: development features and evaluation for read-out v3 (code/readout3.py). CPU only, one process. New files only.
    python readout3_dev.py feats --tag TAG [--to 20 --tinf 12 --reg 1] [--sets PR7,REAL,GT,SYS,NAIVE]
        -> sys/readout3/feat_<TAG>.json: per set, per object (and sample) the v3 features + the truth / label it is checked on.
    python readout3_dev.py eval --tag TAG [--thr JSON] [--log NAME]
        -> prints confusion tables and rates; with --log appends one line to logs/method_variants.jsonl (method READOUT3).
Sets (all at +0):
  PR7   : the 208 PR7 sheets' generated return frames (BASE / LORA_D seed 0), label = probes/pr7/labels_blind.csv; labels noted
          "GLOBAL shift" are mapped to STAYED (C26a ii: a whole-picture shift is STAYED "frame shift"); UNSURE kept apart.
  REAL  : real return frames of all 126 dev recordings (Cam(camera, t_return)), truth = readout_real.json "truth".
  GT    : scene-memory renders of the ground-truth state (sys/t0/GT/p0/s0), truth = rendered state moved vs look-end pose.
  SYS, NAIVE : renders of the 4 sampled states (sys/t0/<row>/p0/s0..s3), truth = rendered state moved (> 2 cm or tilt > 45 deg).
Validation recordings (indices 4, 12, ..., 124 of the sorted dev list) carry val=1 and are excluded from every tuning number
("dev" columns); PR7 recordings are indices 0, 8, ..., 120 (disjoint). probes/pr7b is never read.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
sys.path.insert(1, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(2, B + '/deps/code/released-from-rest/src')
OUTD = Path(OO + '/sys/readout3')
CL = ('STAYED', 'MOVED', 'GONE_ALTERED')
_ITEMS = {}


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def is_val(scene, scenes):
    return int(scenes.index(scene) % 8 == 4)


def render_truth(sc, state_P, state_Q):
    """moved per object (converted-label order) of a rendered state vs the +0 look-end pose (a0fix_golden.outcomes rule)."""
    import egb as E
    if not _ITEMS:
        _ITEMS.update(E.items_for(0))
    it = _ITEMS[sc]
    mv, _, ok = outcomes(it['seen'], np.asarray(state_P, float), np.asarray(state_Q, float))
    return mv, ok


def tilt_deg(q0, q):   # copied from code/a0fix_golden.py (that module imports the forecaster backend)
    def up(q_):
        x, y, z, w = np.moveaxis(np.asarray(q_, float), -1, 0)
        return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return np.degrees(np.arccos(np.clip(np.sum(up(q0) * up(q), -1), -1, 1)))


def outcomes(seen_file, P, Q):   # copied from code/a0fix_golden.py: moved = > 2 cm or tilt > 45 deg vs last valid look pose
    g = np.load(seen_file, allow_pickle=True)
    Pi, Qi, Vi = np.asarray(g['position'], float), np.asarray(g['quaternion'], float), np.asarray(g['valid'], bool)
    K = Pi.shape[1]; p0 = np.full((K, 3), np.nan); q0 = np.full((K, 4), np.nan)
    for c in range(K):
        if Vi[:, c].any():
            j = int(np.nonzero(Vi[:, c])[0][-1]); p0[c], q0[c] = Pi[j, c], Qi[j, c]
    disp = np.linalg.norm(P - p0, axis=-1); tl = tilt_deg(q0, Q)
    fell = tl > 45.0; moved = (disp > 0.02) | fell
    return moved, fell, np.isfinite(disp) & np.isfinite(tl)


def cmd_feats(a):
    import readout3 as R3
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    import egb as E
    T = dict(R3.THRESH); T.update(TO=a.to, TINF=a.tinf, REG=bool(a.reg))
    rr = json.load(open(OO + '/T3/readout_real.json')); scenes = sorted(rr['frames'])
    sets = a.sets.split(',')
    dest = OUTD / ('feat_%s.json' % a.tag)
    assert not dest.exists(), dest
    OUTD.mkdir(parents=True, exist_ok=True)
    res = {s: [] for s in sets}; regs = {s: [] for s in sets}
    t0 = time.time()
    items0 = E.items_for(0) if any(s in sets for s in ('GT', 'SYS', 'NAIVE')) else None
    labels = {}
    if 'PR7' in sets:
        for r in csv.DictReader(open(OO + '/probes/pr7/labels_blind.csv')):
            lab = r['label'].replace('GONE/ALTERED', 'GONE_ALTERED')
            if lab == 'MOVED' and 'GLOBAL shift' in r['note']:
                lab = 'STAYED'
            labels[r['sheet']] = (lab, r['label'], r['note'])
        idx = list(csv.DictReader(open(OO + '/probes/pr7/sheets_index.csv')))
        from pr7_audit_sheets import clip_dir
    for sc in scenes:
        fr = rr['frames'][sc]; pins = sorted(int(k) for k in rr['pins'].get(sc, {}))
        if not pins:
            continue
        seq = g.Seq(sc); cam = fr['camera']; tr = int(fr['t_return'])
        A = sm.Cam(seq, cam, fr['t_turn']); v = is_val(sc, scenes)
        def add(setname, F, extra, truthfn):
            out, reg = R3.features(F, A, pins, T)
            regs[setname].append(dict(scene=sc, val=v, **extra, **reg))
            for k, f in out.items():
                res[setname].append(dict(scene=sc, object=k, val=v, **extra, **truthfn(k), **f))
        if 'REAL' in sets:
            Rf = sm.Cam(seq, cam, fr['t_return'])
            tru = {int(k): x.get('truth') for k, x in rr['pins'][sc].items()}
            add('REAL', Rf.rgb, {}, lambda k: dict(truth=tru.get(k)))
        if 'PR7' in sets:
            for row in ('BASE', 'LORA_D'):
                mine = [x for x in idx if x['scene'] == sc and x['row'] == row]
                if not mine:
                    continue
                d, fold = clip_dir('BASE' if row == 'BASE' else 'LORA', sc)
                F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
                lk = {int(x['object']): labels[x['sheet']] for x in mine}
                def tf(k, lk=lk):
                    l = lk.get(k)
                    return dict(label=l[0] if l else None, label_raw=l[1] if l else None, note=l[2] if l else None)
                add('PR7', F, dict(row=row), tf)
        for row, ns in (('GT', 1), ('SYS', 4), ('NAIVE', 4)):
            if row not in sets:
                continue
            z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); frames = [int(f) for f in z['frames']]
            oids = [int(o) for o in z['object_ids']]
            if row == 'GT':
                i1 = frames.index(tr); states = [(z['position'][i1], z['quaternion'][i1], z['valid'][i1])]
            else:
                src = {'SYS': OO + '/sys/belief2/SYS', 'NAIVE': OO + '/sys/naive'}[row]
                f = np.load('%s/p0/%s_K4.npz' % (src, items0[sc]['item']))
                states = [(f['position'][s], f['quaternion'][s], np.ones(len(oids), bool)) for s in range(4)]
            for s in range(ns):
                p = Path(OO) / 'sys/t0' / row / 'p0' / ('s%d' % s) / sc.replace('/', '__') / str(cam) / ('%05d.png' % tr)
                if not p.exists():
                    continue
                F = np.array(Image.open(p))[..., :3]
                mv, ok = render_truth(sc, states[s][0], states[s][1])
                okv = ok & np.asarray(states[s][2], bool)
                tfun = lambda k: dict(truth=(float(mv[oids.index(k)]) if (k in oids and okv[oids.index(k)]) else None))
                add(row, F, dict(sample=s), tfun)
        n = scenes.index(sc) + 1
        if n % 10 == 0:
            print('%d/%d recordings, %.0f s' % (n, len(scenes), time.time() - t0), flush=True)
    json.dump(dict(T=T, sets=res, reg=regs), open(dest, 'x'))
    print('wrote', dest, {s: len(v) for s, v in res.items()}, '%.0f s' % (time.time() - t0))


def confusion(rows, key='label'):
    labs = ('STAYED', 'MOVED', 'GONE_ALTERED', 'UNSURE')
    M = {l: {c: 0 for c in CL} for l in labs}
    for r in rows:
        if r[key] in M:
            M[r[key]][r['cls']] += 1
    return M


def agree(M):
    n = sum(M[l][c] for l in CL for c in CL); ok = sum(M[l][l] for l in CL)
    po = ok / n if n else float('nan')
    pe = sum(sum(M[l][c] for c in CL) * sum(M[x][l] for x in CL) for l in CL) / n ** 2 if n else float('nan')
    rec = {l: (M[l][l] / sum(M[l].values()) if sum(M[l].values()) else None) for l in CL}
    return dict(n=n, agree=round(po, 4), kappa=round((po - pe) / (1 - pe), 4) if n and pe < 1 else None,
                recall={l: (round(v, 3) if v is not None else None) for l, v in rec.items()})


def hf(rows):
    m = [r for r in rows if r['truth'] == 1]; s = [r for r in rows if r['truth'] == 0]
    H = np.mean([r['cls'] != 'STAYED' for r in m]) if m else float('nan')
    F = np.mean([r['cls'] != 'STAYED' for r in s]) if s else float('nan')
    Hm = np.mean([r['cls'] == 'MOVED' for r in m]) if m else float('nan')
    g_s = np.mean([r['cls'] == 'GONE_ALTERED' for r in s]) if s else float('nan')
    return dict(n_moved=len(m), n_stayed=len(s), H=round(float(H), 4), F=round(float(F), 4), H_movedonly=round(float(Hm), 4),
                gone_on_stayed=round(float(g_s), 4))


def evaluate(D, T, verbose=True, final=False):
    """final=False: only development numbers (validation recordings excluded); final=True adds the all-126 rates."""
    import readout3 as R3
    out = {}
    for sname, rows in D['sets'].items():
        for r in rows:
            r['cls'] = R3.classify(r, T)
            if sname == 'PR7':
                r['label_rawc'] = (r['label_raw'] or '').replace('GONE/ALTERED', 'GONE_ALTERED')
        if sname == 'PR7':
            for row in ('BASE', 'LORA_D'):
                M = confusion([r for r in rows if r['row'] == row])
                out['PR7_' + row] = dict(confusion=M, **agree(M))
                M = confusion([r for r in rows if r['row'] == row], key='label_rawc')
                out['PR7raw_' + row] = dict(confusion=M, **agree(M))
            M = confusion(rows); out['PR7_all'] = dict(confusion=M, **agree(M))
        else:
            out[sname + '_dev'] = hf([r for r in rows if not r['val']])
            if final:
                out[sname + '_all'] = hf(rows)
    if verbose:
        for k, v in out.items():
            if 'confusion' in v:
                print(k, 'n %d agree %.3f kappa %s recall %s' % (v['n'], v['agree'], v['kappa'], v['recall']))
                for l, c in v['confusion'].items():
                    print('   label %-12s -> %s' % (l, ' '.join('%s %d' % (x[:4], c[x]) for x in CL)))
            else:
                print(k, v)
    return out


def cmd_eval(a):
    import readout3 as R3
    D = json.load(open(OUTD / ('feat_%s.json' % a.tag)))
    T = dict(R3.THRESH); T.update(D['T']); T.update(json.loads(a.thr) if a.thr else {})
    print('thresholds', T)
    out = evaluate(D, T, final=a.final)
    if 'GT' in D['sets'] and 'REAL' in D['sets']:
        rt = {(r['scene'], r['object']): r['truth'] for r in D['sets']['REAL']}
        cmp = [(r['truth'], rt.get((r['scene'], r['object']))) for r in D['sets']['GT']]
        print('render-truth check GT vs readout_real truth: n %d equal %d, GT truth None %d; REAL objects %d (moved %d, stayed %d)' % (
            len(cmp), sum(x == y for x, y in cmp), sum(x is None for x, _ in cmp), len(rt),
            sum(v == 1 for v in rt.values()), sum(v == 0 for v in rt.values())))
    if a.dump:
        import readout3 as R3
        for r in D['sets'].get('PR7', []):
            if r['cls'] != r['label'] or a.dump == 'all':
                print('PR7 %s %s obj%d label %s (%s) cls %s s0 %.2f sb %.2f disp %.2f d(%d,%d) tab %.2f new %.2f occl %.2f n %d w %d' % (
                    r['row'], r['scene'][-5:], r['object'], r['label'], r['note'], r['cls'], r['s0'], r['s_best'], r['disp'],
                    r['dy'], r['dx'], r['tab'], r['new'], r['occl'], r['n_inf'], r['w']))
        for s, regs in D['reg'].items():
            sh = [tuple(x['shift']) for x in regs if not x['val']]
            nz = [(x['scene'][-5:], x.get('row', x.get('sample')), x['shift'], x['conf']) for x in regs if not x['val'] and tuple(x['shift']) != (0, 0)]
            print('REG %s: %d frames, %d non-zero shifts: %s' % (s, len(sh), len(nz), nz[:40]))
    if a.log:
        line = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), method='READOUT3', variant=a.log, thresholds=T, feature_tag=a.tag,
                    status='evaluated on development data (validation recordings excluded from *_dev)',
                    PR7={k: dict(n=v['n'], agree=v['agree'], kappa=v['kappa'], recall=v['recall']) for k, v in out.items() if 'confusion' in v},
                    rates={k: v for k, v in out.items() if 'confusion' not in v}, source='code/readout3.py, code/readout3_dev.py')
        with open(OO + '/logs/method_variants.jsonl', 'a') as f:
            f.write(json.dumps(line) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('feats', 'eval')); ap.add_argument('--tag', required=True)
    ap.add_argument('--to', type=float, default=20.0); ap.add_argument('--tinf', type=float, default=12.0)
    ap.add_argument('--reg', type=int, default=1); ap.add_argument('--sets', default='PR7,REAL,GT,SYS,NAIVE')
    ap.add_argument('--thr', default=''); ap.add_argument('--log', default='')
    ap.add_argument('--final', action='store_true', help='also print the all-126 rates (only once thresholds are frozen)')
    ap.add_argument('--dump', default='', help='"err" or "all": per-sheet PR7 features, and registration shifts')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    {'feats': cmd_feats, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
