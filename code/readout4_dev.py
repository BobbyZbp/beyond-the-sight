"""Card RO4: development features and evaluation for read-out v4 (code/readout4.py). CPU only, one process. New files only.
    python readout4_dev.py feats --tag TAG [--sets PR7,VAL,REAL,GT,SYS,NAIVE]
        -> sys/readout4/feat_<TAG>.json: per set, per object (and sample) the v4 features + the label / truth.
    python readout4_dev.py eval --tag TAG [--thr JSON] [--log NAME] [--dump err|all]
        -> binary (STAYED vs NOT-STAYED) and three-class tables on the labelled sheets, real and render rates.
    python readout4_dev.py cv --tag TAG [--log NAME]
        -> cross-validated choice BY RECORDING among the candidate rules in CANDIDATES (leave one recording out).
Development data only (card RO4): PR7 = the 208 PR7 sheets (BASE / LORA_D, +0, recordings 0, 8, ..., 120), label = second
labeller (probes/pr7b/labels_second_blind.csv; the first labeller's is kept beside); VAL = the 512 former validation sheets
(probes/pr7b/labels_valid_blind.csv; BASE / LORA_D, +0 / +2, recordings 4, 12, ..., 124); REAL / GT / SYS / NAIVE as in
code/readout3_dev.py. UNSURE sheets are left out of every number. Generated frames of recordings at indices 2, 10, ..., 122
are never read (asserted); probes/pr7c is never read.
"""
import argparse
import csv
import itertools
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
OUTD = Path(OO + '/sys/readout4')
CL = ('STAYED', 'MOVED', 'GONE_ALTERED')


def frame_path(row, pt, sc):
    s = sc.replace('/', '__')
    if row == 'BASE':
        return Path(OO + '/jobs/run_video/clips/p%d' % pt) / s / 'seed0' / 'readout_frame.png'
    for f in range(5):
        d = Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d/p%d' % (f, f, pt)) / s / 'seed0'
        if (d / 'FINISHED').exists():
            return d / 'readout_frame.png'
    return None


def norm_lab(x):
    return (x or '').strip().upper().replace('GONE/ALTERED', 'GONE_ALTERED')


def load_labels(scenes):
    """-> {(row, point, scene, object): dict(label, label1, note, set)} for PR7 and VAL."""
    L = {}
    first = {r['sheet']: r for r in csv.DictReader(open(OO + '/probes/pr7/labels_blind.csv'))}
    second = {r['sheet']: r for r in csv.DictReader(open(OO + '/probes/pr7b/labels_second_blind.csv'))}
    for r in csv.DictReader(open(OO + '/probes/pr7/sheets_index.csv')):
        sh = r['sheet']; s2 = second.get(sh); s1 = first.get(sh)
        L[(r['row'], 0, r['scene'], int(r['object']))] = dict(set='PR7', label=norm_lab(s2['label']) if s2 else None,
                                                             label1=norm_lab(s1['label']) if s1 else None,
                                                             note=(s2 or {}).get('note', ''), note1=(s1 or {}).get('note', ''))
    for r in csv.DictReader(open(OO + '/probes/pr7b/labels_valid_blind.csv')):
        L[(r['row'], int(r['point']), r['recording'], int(r['object']))] = dict(set='VAL', label=norm_lab(r['label']),
                                                                                label1=None, note=r['note'], note1='')
    for (row, pt, sc, ob) in L:
        assert scenes.index(sc) % 8 != 2, 'forbidden recording'
    return L


def cmd_feats(a):
    import readout4 as R4
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    from readout3_dev import render_truth
    import egb as E
    T = dict(R4.THRESH)
    rr = json.load(open(OO + '/T3/readout_real.json')); scenes = sorted(rr['frames'])
    sets = a.sets.split(',')
    dest = OUTD / ('feat_%s.json' % a.tag)
    assert not dest.exists(), dest
    OUTD.mkdir(parents=True, exist_ok=True)
    res = {s: [] for s in sets}; regs = {s: [] for s in sets}
    t0 = time.time()
    items0 = E.items_for(0) if any(s in sets for s in ('GT', 'SYS', 'NAIVE')) else None
    L = load_labels(scenes)
    gen = sorted({(k[0], k[1], k[2]) for k, v in L.items() if v['set'] in sets})
    for sc in scenes:
        fr = rr['frames'][sc]; pins = sorted(int(k) for k in rr['pins'].get(sc, {}))
        if not pins:
            continue
        seq = g.Seq(sc); cam = fr['camera']; tr = int(fr['t_return'])
        A = sm.Cam(seq, cam, fr['t_turn']); idx = scenes.index(sc)

        def add(setname, F, extra, truthfn):
            out, reg = R4.features(F, A, pins, T)
            regs[setname].append(dict(scene=sc, idx=idx, **extra, **reg))
            for k, f in out.items():
                res[setname].append(dict(scene=sc, idx=idx, object=k, **extra, **truthfn(k), **f))
        if 'REAL' in sets:
            Rf = sm.Cam(seq, cam, fr['t_return'])
            tru = {int(k): x.get('truth') for k, x in rr['pins'][sc].items()}
            add('REAL', Rf.rgb, {}, lambda k: dict(truth=tru.get(k)))
        for (row, pt, s2) in gen:
            if s2 != sc:
                continue
            assert idx % 8 != 2
            fp = frame_path(row, pt, sc)
            if fp is None or not fp.exists():
                print('missing frame', row, pt, sc); continue
            F = np.array(Image.open(fp))[..., :3]
            st = L[[k for k in L if k[:3] == (row, pt, sc)][0]]['set']
            add(st, F, dict(row=row, point=pt), lambda k, row=row, pt=pt: dict(**(L.get((row, pt, sc, k)) or dict(label=None))))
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
        n = idx + 1
        if n % 10 == 0:
            print('%d/%d recordings, %.0f s' % (n, len(scenes), time.time() - t0), flush=True)
    json.dump(dict(T=T, sets=res, reg=regs), open(dest, 'x'))
    print('wrote', dest, {s: len(v) for s, v in res.items()}, '%.0f s' % (time.time() - t0))


# ---------------------------------------------------------------- evaluation
def labelled(D):
    rows = []
    for st in ('PR7', 'VAL'):
        rows += [r for r in D['sets'].get(st, []) if r.get('label') in CL]
    return rows


def binstats(rows, pred):
    """rows with 'label'; pred(row) -> True for NOT-STAYED. -> dict agreement, kappa, recall S / NS, n."""
    y = np.array([r['label'] != 'STAYED' for r in rows]); p = np.array([pred(r) for r in rows])
    return binfromyp(y, p)


def binfromyp(y, p):
    n = len(y)
    if n == 0:
        return dict(n=0)
    po = float((y == p).mean())
    pe = float(y.mean() * p.mean() + (1 - y.mean()) * (1 - p.mean()))
    return dict(n=int(n), n_S=int((~y).sum()), n_NS=int(y.sum()), agree=round(po, 4),
                kappa=round((po - pe) / (1 - pe), 4) if pe < 1 else None,
                rec_S=round(float((~p[~y]).mean()), 4) if (~y).any() else None,
                rec_NS=round(float(p[y].mean()), 4) if y.any() else None,
                S_to_NS=int((p & ~y).sum()), NS_to_S=int((~p & y).sum()))


def rates(rows, pred):
    m = [r for r in rows if r.get('truth') == 1]; s = [r for r in rows if r.get('truth') == 0]
    return dict(n_moved=len(m), n_stayed=len(s), H=round(float(np.mean([pred(r) for r in m])), 4) if m else None,
                F=round(float(np.mean([pred(r) for r in s])), 4) if s else None)


def make_pred(T):
    import readout4 as R4
    TT = dict(R4.THRESH); TT.update(T)
    return lambda r: R4.binary(r, TT)


def report(D, T, verbose=True):
    import readout4 as R4
    TT = dict(R4.THRESH); TT.update(T); pred = make_pred(T)
    out = {}
    lab = labelled(D)
    for name, sub in (('all', lab), ('PR7', [r for r in lab if r['set'] == 'PR7']), ('VAL', [r for r in lab if r['set'] == 'VAL']),
                      ('BASE', [r for r in lab if r['row'] == 'BASE']), ('LORA_D', [r for r in lab if r['row'] == 'LORA_D']),
                      ('p0', [r for r in lab if r['point'] == 0]), ('p2', [r for r in lab if r['point'] == 2])):
        out['bin_' + name] = binstats(sub, pred)
    M = {l: {c: 0 for c in CL} for l in CL}
    for r in lab:
        M[r['label']][R4.classify(r, TT)] += 1
    out['three_class'] = M
    for st in ('REAL', 'GT', 'SYS', 'NAIVE'):
        if st in D['sets']:
            out[st] = rates(D['sets'][st], pred)
    if verbose:
        for k, v in out.items():
            print(k, v)
    return out


# candidate rules for the cross-validated choice (a handful, each a small threshold set; keys as in readout4.THRESH)
def candidates():
    v3 = dict(DISP='disp', DMIN=0.25, SMV=0.6, SST=0.5, SALT=0.4, TABMAX=0.15, DGAIN=0.15, DTOP=9.0, HTOP=-1.0, HTAB=9.0,
              SHEAD=9.0, OCC=9.0)
    resc = dict(SHEAD=0.8, OCC=0.5)                       # head at its place, body hidden by something in front -> STAYED
    hg = dict(HTOP=0.3, HTAB=0.15)                        # head missing at its place, place shows table -> NOT-STAYED
    C = {'c0_v3': v3,
         'c1_rescue': dict(v3, **resc),
         'c2_rescue_headgone': dict(v3, **resc, **hg),
         'c3_c2_dn.22': dict(v3, **resc, **hg, DISP='dn', DMIN=0.22),
         'c4_c2_dn.25': dict(v3, **resc, **hg, DISP='dn', DMIN=0.25),
         'c5_c2_dn.20': dict(v3, **resc, **hg, DISP='dn', DMIN=0.20),
         'c6_c2_htop.2': dict(v3, **resc, HTOP=0.2, HTAB=0.15),
         'c7_c3_headaway.3': dict(v3, **resc, **hg, DISP='dn', DMIN=0.22, DTOP=0.3)}
    return C


def score_rule(y, p):
    """selection criterion: the smaller of the two binary recalls (ties: agreement)."""
    st = binfromyp(y, p)
    return (min(st['rec_S'] or 0, st['rec_NS'] or 0), st['agree'])


def cmd_cv(a):
    D = json.load(open(OUTD / ('feat_%s.json' % a.tag)))
    lab = labelled(D)
    C = candidates()
    y = np.array([r['label'] != 'STAYED' for r in lab]); recs = np.array([r['scene'] for r in lab])
    P = {n: np.array([make_pred(T)(r) for r in lab]) for n, T in C.items()}
    real = D['sets'].get('REAL', []); gt = D['sets'].get('GT', [])
    ok_real, rr_ = {}, {}
    for n, T in C.items():   # admissible: real-frame C26 (b) and ground-truth-render C26b (2) limits (truth-based, no labels)
        R = rates(real, make_pred(T)); G = rates(gt, make_pred(T)); rr_[n] = dict(REAL=R, GT=G)
        ok_real[n] = bool(R['H'] >= .74 and R['F'] <= .04 and G['H'] >= R['H'] - .05 and G['F'] <= R['F'] + .03)
    fitted = {n: binfromyp(y, P[n]) for n in C}
    for n in C:   # one log line per candidate (fitted numbers on all development sheets)
        sub = {nm: binfromyp(y[m], P[n][m]) for nm, m in (('BASE', np.array([r['row'] == 'BASE' for r in lab])),
                                                          ('LORA_D', np.array([r['row'] == 'LORA_D' for r in lab])))}
        line = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), method='READOUT4', variant='%s/%s' % (a.log or 'cv', n), thresholds=C[n],
                    feature_tag=a.tag, status='candidate in the cross-validated choice; fitted numbers on development sheets',
                    fitted=fitted[n], fitted_rows=sub, rates=rr_[n], admissible=ok_real[n], source='code/readout4_dev.py cv')
        with open(OO + '/logs/method_variants.jsonl', 'a') as f:
            f.write(json.dumps(line) + '\n')
    best_fit = max((n for n in C if ok_real[n]), key=lambda n: score_rule(y, P[n]))
    cvp = np.zeros(len(y), bool); chosen = {}
    for rc in sorted(set(recs)):
        tr = recs != rc
        b = max((n for n in C if ok_real[n]), key=lambda n: score_rule(y[tr], P[n][tr]))
        chosen[rc] = b; cvp[~tr] = P[b][~tr]
    out = dict(fitted_best=best_fit, fitted=fitted[best_fit], cv=binfromyp(y, cvp),
               cv_BASE=binfromyp(y[np.array([r['row'] == 'BASE' for r in lab])], cvp[np.array([r['row'] == 'BASE' for r in lab])]),
               cv_LORA_D=binfromyp(y[np.array([r['row'] == 'LORA_D' for r in lab])], cvp[np.array([r['row'] == 'LORA_D' for r in lab])]),
               chosen_counts={n: list(chosen.values()).count(n) for n in set(chosen.values())}, n_candidates=len(C),
               real_ok=sum(ok_real.values()))
    for k, v in out.items():
        print(k, v)
    top = sorted(C, key=lambda n: score_rule(y, P[n]), reverse=True)[:12]
    for n in top:
        print('  %-22s adm %s %s REAL %s/%s GT %s/%s' % (n, ok_real[n], fitted[n], rr_[n]['REAL']['H'], rr_[n]['REAL']['F'],
                                                       rr_[n]['GT']['H'], rr_[n]['GT']['F']))
    if a.log:
        line = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), method='READOUT4', variant=a.log, kind='cv by recording',
                    candidates=C, feature_tag=a.tag, result=out, source='code/readout4.py, code/readout4_dev.py')
        with open(OO + '/logs/method_variants.jsonl', 'a') as f:
            f.write(json.dumps(line) + '\n')


def cmd_eval(a):
    D = json.load(open(OUTD / ('feat_%s.json' % a.tag)))
    T = json.loads(a.thr) if a.thr else {}
    print('thresholds', T)
    out = report(D, T)
    if a.dump:
        import readout4 as R4
        TT = dict(R4.THRESH); TT.update(T); pred = make_pred(T)
        for r in labelled(D):
            if (pred(r) != (r['label'] != 'STAYED')) or a.dump == 'all':
                print('%s %s p%d %s obj%d %s pred %s | s0 %.2f sb %.2f dn %.2f dxw %.2f d(%.1f,%.1f) top s0 %.2f sb %.2f dxw %.2f '
                      'bot s0 %.2f sb %.2f dxw %.2f | tab %.2f occ0 %.2f w %d | %s' % (
                          r['set'], r['row'], r['point'], r['scene'][-5:], r['object'], r['label'], 'NS' if pred(r) else 'S',
                          r['s0'], r['s_best'], r['dn'], r['dxw'], r['dys'], r['dxs'], r['s0_top'], r['sb_top'], r['dxw_top'],
                          r['s0_bot'], r['sb_bot'], r['dxw_bot'], r['tab'], r['occ0'], r['w'], r.get('note', '')))
    if True:   # every evaluated variant is logged
        line = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), method='READOUT4', variant=a.log or ('eval ' + json.dumps(T, sort_keys=True)),
                    thresholds=T, feature_tag=a.tag,
                    status='evaluated on development data (PR7 + former validation sheets, real frames, renders)', result=out,
                    source='code/readout4.py, code/readout4_dev.py')
        with open(OO + '/logs/method_variants.jsonl', 'a') as f:
            f.write(json.dumps(line) + '\n')


def cmd_v3check(a):
    """v3's own rule (code/readout3.py classify, frozen THRESH) on the cached features must equal v3's stored per-sheet
    classes on the former validation sheets (reports_w/RO3_adoption.json): checks that the v4 features copy v3's."""
    import readout3 as R3
    D = json.load(open(OUTD / ('feat_%s.json' % a.tag)))
    st = {(x['row'], x['point'], x['scene'], x['object']): x['cls'] for x in json.load(open(OO + '/reports_w/RO3_adoption.json'))['per_sheet']}
    rows = [r for r in D['sets'].get('VAL', []) if (r['row'], r['point'], r['scene'], r['object']) in st]
    same = sum(R3.classify(r, R3.THRESH) == st[(r['row'], r['point'], r['scene'], r['object'])] for r in rows)
    print('v3 classes from v4 features vs RO3_adoption per-sheet: %d / %d equal (stored %d)' % (same, len(rows), len(st)))
    lab = labelled(D)
    out = binstats(lab, lambda r: R3.classify(r, R3.THRESH) != 'STAYED')
    print('v3 binary on all labelled dev sheets', out)
    for nm in ('PR7', 'VAL'):
        print('  ', nm, binstats([r for r in lab if r['set'] == nm], lambda r: R3.classify(r, R3.THRESH) != 'STAYED'))
    for nm in ('BASE', 'LORA_D'):
        print('  ', nm, binstats([r for r in lab if r['row'] == nm], lambda r: R3.classify(r, R3.THRESH) != 'STAYED'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('feats', 'eval', 'cv', 'v3check')); ap.add_argument('--tag', required=True)
    ap.add_argument('--sets', default='PR7,VAL,REAL,GT,SYS,NAIVE')
    ap.add_argument('--thr', default=''); ap.add_argument('--log', default=''); ap.add_argument('--dump', default='')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    {'feats': cmd_feats, 'eval': cmd_eval, 'cv': cmd_cv, 'v3check': cmd_v3check}[a.cmd](a)


if __name__ == '__main__':
    main()
