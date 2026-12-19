"""Scores the GPU parts of the "Does it overfit?" tests exactly as overfit/STEP1_DESIGN.md (+ Amendments 0-1) wrote them. Written
2026-12-12 ~01:00 ET, before any GPU clip or loss of these tests existed. CPU only.
  T2  train vs held-out, video: DiD = [LoRA - base]_held-out - [LoRA - base]_train, all-pin moved Brier per unit (fold, recording),
      two-sample bootstrap over units (10,000, default_rng(0)); one-sided p for DiD > 0, Holm over +0/+2/+8.
      OVERFIT at a point: DiD > +0.02 and Holm-rejected. INCONCLUSIVE at a point: 95 % CI half-width > 0.05. Secondary: recall of
      really-moved pins (p >= 0.5), moved-call rate on stayed pins.
  T2b loss: per window, mean over the 5 sigmas; per unit mean; R = held-out mean / train mean - 1 for the adapter (pooled over
      folds; per fold reported). OVERFIT-LOSS if R > 0.05 and CI entirely above 0. Base's R reported as the difficulty control.
  T4c cubes, fold-0 adapter vs base (seeds 0-2 both): "transfers" if +0 recall LoRA - base CI entirely above 0; "breaks" if all-cube
      moved Brier LoRA - base CI entirely above 0 at +0 or +8. Paired bootstrap over recordings.
  T5  fold-0 adapter and base, +0: per pin, E2 change = |p_static - p_orig|, E1 agreement = 1 - |p_mirror - p_orig|; per recording
      means; D = [LoRA - base]_train - [LoRA - base]_held-out (two-sample bootstrap). MEMORIZER if D < -0.10 with CI entirely below 0
      (E2 or E1). Also: share of pins whose p falls under E2 (implied direction); seed 0 vs 1 agreement of the unedited clips (ceiling).
  T6  held-out moved Brier at 25 % minus at 100 % (folds 0 and 2 pooled, paired by recording): OVERFITS-AT-SMALL-DATA if > +0.02 with
      CI entirely above 0 AND the T2b loss gap at 25 % exceeds the gap at 100 %. Otherwise the slope is reported.
Guards (-> VOID for that test): a clip made with the wrong adapter, edit or row; a held-out recording in the adapter's training list;
a training-side recording outside it. Incomplete units -> the test is reported as INCOMPLETE with counts, never scored on a subset.
  python ovf_score.py [--tests t2,t2b,t4c,t5,t6] [--selftest]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from PIL import Image  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RUN = OO + '/jobs/run_ovf'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
SEEDS = (0, 1, 2)
B = 10000
RES = OO + '/overfit/results'


# ---------- read-out (identical to e3_curve/ovf_curve cmd_read for bowling and cube_video.py for cubes) ----------
_cache = {}


def _readers():
    if not _cache:
        from readout_rule import read
        from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
        _cache.update(read=read, g=g, sm=sm)
    return _cache


def read_clips(base, point, scenes, cube=False, expect=None, per_seed=False):
    """-> ({(scene, obj): p}, {scene: n_finished_seeds}, guard problems). p over seeds 0-2; only pins read in all 3 seeds."""
    R = _readers()
    rr = json.load(open(OO + ('/cube/readout_real.json' if cube else '/T3/readout_real.json')))
    p, nfin, bad, ps = {}, {}, [], {}
    for s in scenes:
        fr = rr['frames'][s]
        ids = sorted(int(k) for k in rr['pins'][s])
        dirs = [Path(base) / ('p%d' % point) / s.replace('/', '__') / ('seed%d' % k) for k in SEEDS]
        nfin[s] = sum((d / 'FINISHED').exists() for d in dirs)
        if nfin[s] < len(SEEDS):
            continue
        for d in dirs:
            m = json.load(open(d / 'meta.json'))
            for key, val in (expect or {}).items():
                if (m.get(key) or '') != val and not (key == 'lora' and str(m.get('lora') or '').endswith(val)):
                    bad.append((str(d), key, m.get(key), val))
        seq = R['g'].Seq(s)
        A = R['sm'].Cam(seq, fr['camera'], fr['t_turn'])
        reads = []
        for d in dirs:
            F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
            out, _ = R['read'](F, A, ids)
            reads.append({k: not v['stayed'] for k, v in out.items()})
        for k in ids:
            v = [r[k] for r in reads if k in r]
            if len(v) == len(SEEDS):
                p[(s, k)] = float(np.mean(v)); ps[(s, k)] = [float(x) for x in v]
    return (p, nfin, bad, ps) if per_seed else (p, nfin, bad)


def read_p(path):
    d = json.load(open(path))
    return {(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1])): v for k, v in d['p'].items() if d['K_per_pin'][k] == len(SEEDS)}


def truth_bowl(k):
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
    return {(o['scene'], int(o['object'])): float(o['outcome']) for o in P if o['method'] == 'FROZEN'}


def real_bowl():
    R = json.load(open(OO + '/T3/readout_real.json'))['pins']
    return {(s, int(o)): float(v['moved']) for s, d in R.items() for o, v in d.items()}


# ---------- statistics ----------
def boot_paired(x):
    x = np.asarray(x, float)
    idx = np.random.default_rng(0).integers(0, len(x), size=(B, len(x)))
    bs = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs


def boot_two(a, b, stat=lambda a, b: a.mean() - b.mean()):
    """two-sample bootstrap: a and b resampled independently (same generator, a first)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    ia = rng.integers(0, len(a), size=(B, len(a))); ib = rng.integers(0, len(b), size=(B, len(b)))
    bs = np.array([stat(a[ia[i]], b[ib[i]]) for i in range(B)])
    return float(stat(a, b)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs


def boot_cluster(held, train, stat=lambda h, t: h.mean() - t.mean()):
    """held, train: {(fold, recording): value}. Resample RECORDINGS (the design's unit) with replacement, default_rng(0), B; a drawn
    recording brings all its held-out and training-side units. Returns (point, lo, hi, bootstrap array)."""
    recs = sorted({r for _, r in held} | {r for _, r in train})
    ix = {r: i for i, r in enumerate(recs)}
    hv = [[] for _ in recs]; tv = [[] for _ in recs]
    for (_, r), v in held.items():
        hv[ix[r]].append(v)
    for (_, r), v in train.items():
        tv[ix[r]].append(v)
    idx = np.random.default_rng(0).integers(0, len(recs), size=(B, len(recs)))
    bs = np.empty(B)
    for b in range(B):
        h = np.array([x for i in idx[b] for x in hv[i]]); t = np.array([x for i in idx[b] for x in tv[i]])
        bs[b] = stat(h, t) if len(h) and len(t) else np.nan
    bs = bs[~np.isnan(bs)]
    return float(stat(np.array(list(held.values())), np.array(list(train.values())))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs


def holm(ps, alpha=0.05):
    o = np.argsort(ps); rej = [False] * len(ps)
    for rk, i in enumerate(o):
        if ps[i] <= alpha / (len(ps) - rk):
            rej[i] = True
        else:
            break
    return rej


def per_unit(keys, f):
    d = {}
    for q in keys:
        d.setdefault(q[0], []).append(f(q))
    return {s: float(np.mean(v)) for s, v in d.items()}


# ---------- T2 ----------
def t2(src=None):
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    draws = json.load(open(OO + '/overfit/draws.json'))['train_draw']
    real = real_bowl(); out = dict(points={}, guard=[], complete=True)
    stats = {}
    for k in (0, 2, 8):
        truth = truth_bowl(k); base = read_p(OO + '/T3/video_s012_p%d.json' % k)
        units = {'held': {}, 'train': {}}
        for K in range(5):
            tr = set(open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split())
            held = read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k))
            assert all(fold[s] == K and s not in tr for s, _ in held)
            if src is None:
                trp, nfin, bad = read_clips(RUN + '/clips_T2_LORA_f%d' % K, k, draws[str(K)], expect=dict(lora='/f%d/adapter/final' % K, row='T2_LORA_f%d' % K))
                out['guard'] += bad
                miss = [s for s in draws[str(K)] if nfin[s] < 3]
                if miss:
                    out['complete'] = False; out.setdefault('missing', {})['f%d_p%d' % (K, k)] = len(miss)
            else:
                trp = src(K, k, draws[str(K)], truth, base, held)
            assert all(s in tr for s, _ in trp), 'training-side recording outside the training list'
            for side, P in (('held', held), ('train', trp)):
                keys = sorted(q for q in P if q in base and q in real and q in truth)
                for s, v in per_unit(keys, lambda q: (P[q] - truth[q]) ** 2 - (base[q] - truth[q]) ** 2).items():
                    units[side][(K, s)] = dict(d=v)
                for name, sel, f in (('recall', lambda q: truth[q] == 1, lambda q: float(P[q] >= 0.5) - float(base[q] >= 0.5)),
                                     ('stayed_calls', lambda q: truth[q] == 0, lambda q: P[q] - base[q]),
                                     ('lora_brier', lambda q: True, lambda q: (P[q] - truth[q]) ** 2),
                                     ('base_brier', lambda q: True, lambda q: (base[q] - truth[q]) ** 2)):
                    for s, v in per_unit([q for q in keys if sel(q)], f).items():
                        units[side].setdefault((K, s), {})[name] = v
        if not out['complete'] and src is None:
            continue
        H_ = {q: u['d'] for q, u in units['held'].items()}; T_ = {q: u['d'] for q, u in units['train'].items()}
        m, lo, hi, bs = boot_cluster(H_, T_)
        p1 = (1 + np.sum(bs <= 0)) / (1 + B)
        r = dict(did=m, lo=lo, hi=hi, p_one_sided=float(p1), n_held=len(H_), n_train=len(T_), half_width=(hi - lo) / 2)
        for name in ('recall', 'stayed_calls', 'lora_brier', 'base_brier'):
            a = {q: u[name] for q, u in units['held'].items() if name in u}; b = {q: u[name] for q, u in units['train'].items() if name in u}
            if name in ('lora_brier', 'base_brier'):
                r[name] = dict(held=float(np.mean(list(a.values()))), train=float(np.mean(list(b.values()))))
            else:
                mm, l2, h2, _ = boot_cluster(a, b); r['did_' + name] = dict(did=mm, lo=l2, hi=h2, n_held=len(a), n_train=len(b))
        stats[k] = r
    if stats:
        rej = holm([stats[k]['p_one_sided'] for k in sorted(stats)])
        for (k, r), rj in zip(sorted(stats.items()), rej):
            r['holm_rejected'] = bool(rj)
            r['verdict'] = 'OVERFIT' if (r['did'] > 0.02 and rj) else ('INCONCLUSIVE' if r['half_width'] > 0.05 else 'no gap detected')
            out['points']['+%d' % k] = r
    if out['guard']:
        out['verdict'] = 'VOID (adapter/row mismatch)'
    elif not out['complete'] and src is None:
        out['verdict'] = 'INCOMPLETE'
    else:
        v = [r['verdict'] for r in out['points'].values()]
        out['verdict'] = 'OVERFIT' if 'OVERFIT' in v else ('INCONCLUSIVE' if 'INCONCLUSIVE' in v else 'no train/held-out gap detected')
    return out


# ---------- T2b ----------
def loss_units(path):
    r = json.load(open(path))
    u = {}
    for w in r['windows']:
        u.setdefault((w['split'], w['scene']), []).append((np.mean(w['lora']), np.mean(w['base'])))
    return {k: np.array(v).mean(0) for k, v in u.items()}


def ratio_test(held, train):
    st = lambda a, b: a.mean() / b.mean() - 1
    return boot_two(held, train, st)[:3]


def t2b(paths=None):
    paths = paths or {K: RUN + '/loss/T2B_f%d.json' % K for K in range(5)}
    missing = [K for K, p in paths.items() if not os.path.exists(p)]
    if missing:
        return dict(verdict='INCOMPLETE', missing_folds=missing)
    out = dict(folds={})
    allu = {'held': [], 'train': []}; cl = {'held': {}, 'train': {}}
    for K, p in paths.items():
        u = loss_units(p)
        h = np.array([v for (sp, _), v in u.items() if sp == 'heldout']); t = np.array([v for (sp, _), v in u.items() if sp == 'train'])
        allu['held'].append(h); allu['train'].append(t)
        for (sp, sc), v in u.items():
            cl['held' if sp == 'heldout' else 'train'][(K, sc)] = v
        out['folds'][K] = dict(lora=ratio_test(h[:, 0], t[:, 0]), base=ratio_test(h[:, 1], t[:, 1]), n_held=len(h), n_train=len(t),
                               lora_train=float(t[:, 0].mean()), lora_held=float(h[:, 0].mean()), base_train=float(t[:, 1].mean()), base_held=float(h[:, 1].mean()))
    h = np.concatenate(allu['held']); t = np.concatenate(allu['train'])
    st = lambda a, b: a.mean() / b.mean() - 1
    lo_ = boot_cluster({q: v[0] for q, v in cl['held'].items()}, {q: v[0] for q, v in cl['train'].items()}, st)[:3]
    ba = boot_cluster({q: v[1] for q, v in cl['held'].items()}, {q: v[1] for q, v in cl['train'].items()}, st)[:3]
    out['pooled'] = dict(lora=lo_, base=ba, n_held=len(h), n_train=len(t))
    out['verdict'] = 'OVERFIT-LOSS' if (lo_[0] > 0.05 and lo_[1] > 0) else 'no loss gap above 5 %'
    return out


# ---------- T4c ----------
def t4c():
    out = dict(points={})
    rr = json.load(open(OO + '/cube/readout_real.json'))
    for k in (0, 8):
        P = json.load(open(OO + '/cube/pins_p%d.json' % k))
        scenes = sorted({r['scene'] for r in P})
        truth = {(r['scene'], int(r['object'])): r for r in P}
        L, nl, bad = read_clips(RUN + '/clips_T4C_LORA_f0', k, scenes, cube=True, expect=dict(lora='/f0/adapter/final', row='T4C_LORA_f0'))
        Bs, nb, _ = read_clips(OO + '/jobs/run_cube/clips', k, scenes, cube=True)
        miss = [s for s in scenes if nl[s] < 3 or nb[s] < 3]
        if bad:
            out['points']['+%d' % k] = dict(verdict='VOID', guard=bad[:5]); continue
        if miss:
            out['points']['+%d' % k] = dict(verdict='INCOMPLETE', missing=len(miss), recordings=len(scenes)); continue
        keys = sorted(q for q in L if q in Bs and q in truth and str(q[1]) in rr['pins'][q[0]])
        y = {q: float(truth[q]['outcome'] > 0) for q in keys}
        d = per_unit(keys, lambda q: (L[q] - y[q]) ** 2 - (Bs[q] - y[q]) ** 2)
        m, lo, hi, _ = boot_paired(list(d.values()))
        r = dict(brier_diff=dict(mean=m, lo=lo, hi=hi, n_rec=len(d)), lora_brier=float(np.mean(list(per_unit(keys, lambda q: (L[q] - y[q]) ** 2).values()))),
                 base_brier=float(np.mean(list(per_unit(keys, lambda q: (Bs[q] - y[q]) ** 2).values()))), pins=len(keys))
        if k == 0:
            mv = [q for q in keys if y[q] == 1]
            d2 = per_unit(mv, lambda q: float(L[q] >= 0.5) - float(Bs[q] >= 0.5))
            m2, l2, h2, _ = boot_paired(list(d2.values()))
            r['recall_diff'] = dict(mean=m2, lo=l2, hi=h2, n_rec=len(d2))
        out['points']['+%d' % k] = r
    pts = out['points']
    if any('verdict' in v for v in pts.values()):
        out['verdict'] = 'VOID' if any(v.get('verdict') == 'VOID' for v in pts.values()) else 'INCOMPLETE'
    else:
        tr = pts['+0']['recall_diff']['lo'] > 0
        br = any(pts[p]['brier_diff']['lo'] > 0 for p in pts)
        out['verdict'] = ('transfers' if tr else 'does not transfer (recall)') + '; ' + ('breaks' if br else 'does not break (Brier)')
    return out


# ---------- T5 ----------
def t5():
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    draws = json.load(open(OO + '/overfit/draws.json'))['train_draw']
    held_s = sorted(s for s in fold if fold[s] == 0); train_s = sorted(draws['0'])
    truth = truth_bowl(0); real = real_bowl()
    held_s = sorted({s for s, _ in truth if s in held_s})
    out = {}
    orig = {'LORA': {}, 'BASE': read_p(OO + '/T3/video_s012_p0.json')}
    orig['LORA'].update(read_p(OO + '/T3/lora_full_f0_p0.json'))
    tp, nf, bad = read_clips(RUN + '/clips_T2_LORA_f0', 0, train_s, expect=dict(lora='/f0/adapter/final', row='T2_LORA_f0'))
    if bad or any(nf[s] < 3 for s in train_s):
        return dict(verdict='VOID' if bad else 'INCOMPLETE (unedited training-side LoRA clips: T2 fold 0, +0)')
    orig['LORA'].update(tp)
    ed = {}
    for e in ('MIRROR', 'STATIC'):
        for mdl in ('LORA', 'BASE'):
            row = 'T5_%s_%s' % (e, 'LORA_f0' if mdl == 'LORA' else 'BASE')
            exp = dict(edit=e.lower(), row=row)
            if mdl == 'LORA':
                exp['lora'] = '/f0/adapter/final'
            P, nf, bad = read_clips(RUN + '/clips_' + row, 0, held_s + train_s, expect=exp)
            if bad:
                return dict(verdict='VOID', guard=bad[:5])
            if any(nf[s] < 3 for s in held_s + train_s):
                return dict(verdict='INCOMPLETE', row=row, missing=sum(nf[s] < 3 for s in held_s + train_s))
            ed[(e, mdl)] = P
    for e, f, name in (('STATIC', lambda pe, po: abs(pe - po), 'E2_change'), ('MIRROR', lambda pe, po: 1 - abs(pe - po), 'E1_agreement')):
        side = {}
        for sname, ss in (('train', train_s), ('held', held_s)):
            keys = sorted(q for q in truth if q[0] in ss and q in real and all(q in ed[(e, m)] and q in orig[m] for m in ('LORA', 'BASE')))
            dl = per_unit(keys, lambda q: f(ed[(e, 'LORA')][q], orig['LORA'][q]) - f(ed[(e, 'BASE')][q], orig['BASE'][q]))
            side[sname] = dl
            for m in ('LORA', 'BASE'):
                out.setdefault(name + '_means', {})['%s_%s' % (m, sname)] = float(np.mean(list(per_unit(keys, lambda q: f(ed[(e, m)][q], orig[m][q])).values())))
                if e == 'STATIC':
                    out.setdefault('E2_share_p_falls', {})['%s_%s' % (m, sname)] = float(np.mean([ed[(e, m)][q] < orig[m][q] for q in keys]))
                    out.setdefault('E2_share_p_rises', {})['%s_%s' % (m, sname)] = float(np.mean([ed[(e, m)][q] > orig[m][q] for q in keys]))
        m_, lo, hi, _ = boot_two(list(side['train'].values()), list(side['held'].values()))
        out[name] = dict(D=m_, lo=lo, hi=hi, memorizer=bool(m_ < -0.10 and hi < 0), n_train=len(side['train']), n_held=len(side['held']))
    out['verdict'] = 'MEMORIZER' if (out['E2_change']['memorizer'] or out['E1_agreement']['memorizer']) else 'no memorizer signature'
    return out


# ---------- T6 ----------
def t6(t2b_res=None):
    out = dict(sizes={})
    for K in (0, 2):
        full = {k: read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k)) for k in (0, 2, 8)}
        for F in (25, 50):
            root = OO + '/jobs/run_ovf_t6/f%d_%d' % (K, F)
            if not os.path.exists(root + '/adapter/FINISHED'):
                out['sizes']['f%d_%d' % (K, F)] = dict(verdict='INCOMPLETE (no adapter)'); continue
            fin = json.load(open(root + '/adapter/FINISHED'))
            ent = dict(steps=fin.get('steps'), points={})
            if fin.get('steps') != 525:                  # design: exactly 525 steps, so step count is not confounded with data size
                out['sizes']['f%d_%d' % (K, F)] = dict(verdict='VOID (trained %s steps, not 525)' % fin.get('steps')); continue
            held = sorted({s for s, _ in full[0]})
            for k in (0, 2, 8):
                truth = truth_bowl(k); real = real_bowl()
                P, nf, bad = read_clips(root + '/clips_T6_f%d_%d' % (K, F), k, sorted({s for s, _ in full[k]}),
                                        expect=dict(lora='f%d_%d/adapter/final' % (K, F), row='T6_f%d_%d' % (K, F)))
                if bad:
                    ent['points']['+%d' % k] = dict(verdict='VOID', guard=bad[:3]); continue
                miss = sum(v < 3 for v in nf.values())
                keys = sorted(q for q in P if q in full[k] and q in truth and q in real)
                ent['points']['+%d' % k] = dict(missing=miss,
                                                small=per_unit(keys, lambda q: (P[q] - truth[q]) ** 2), full=per_unit(keys, lambda q: (full[k][q] - truth[q]) ** 2),
                                                small_recall=per_unit([q for q in keys if truth[q] == 1], lambda q: float(P[q] >= 0.5)),
                                                full_recall=per_unit([q for q in keys if truth[q] == 1], lambda q: float(full[k][q] >= 0.5)),
                                                small_stayed=per_unit([q for q in keys if truth[q] == 0], lambda q: P[q]),
                                                full_stayed=per_unit([q for q in keys if truth[q] == 0], lambda q: full[k][q]))
            lp = root + '/loss/T6_f%d_%d.json' % (K, F)
            if os.path.exists(lp):
                u = loss_units(lp)
                h = np.array([v for (sp, _), v in u.items() if sp == 'heldout']); t = np.array([v for (sp, _), v in u.items() if sp == 'train'])
                ent['loss_gap'] = ratio_test(h[:, 0], t[:, 0])
            ent['held'] = len(held)
            out['sizes']['f%d_%d' % (K, F)] = ent
    summ = {}
    for F in (25, 50):
        for k in (0, 2, 8):
            d = []
            ok = True
            for K in (0, 2):
                e = out['sizes'].get('f%d_%d' % (K, F), {})
                pt = e.get('points', {}).get('+%d' % k)
                if not pt or pt.get('verdict') or pt.get('missing'):
                    ok = False; continue
                d += [pt['small'][s] - pt['full'][s] for s in pt['small']]
            if ok and d:
                m, lo, hi, _ = boot_paired(d)
                summ['%d|+%d' % (F, k)] = dict(diff_small_minus_full=m, lo=lo, hi=hi, n=len(d))
    out['summary'] = summ
    gap100 = (t2b_res or {}).get('folds', {})
    g25 = [out['sizes'].get('f%d_25' % K, {}).get('loss_gap') for K in (0, 2)]
    g100 = [gap100.get(K, {}).get('lora') for K in (0, 2)]
    out['loss_gaps'] = dict(at25=g25, at100=g100)
    if all('25|+%d' % k in summ for k in (0, 2, 8)) and all(g25) and all(g100):
        hit = any(summ['25|+%d' % k]['diff_small_minus_full'] > 0.02 and summ['25|+%d' % k]['lo'] > 0 for k in (0, 2, 8))
        gap_up = np.mean([g[0] for g in g25]) > np.mean([g[0] for g in g100])
        out['verdict'] = 'OVERFITS-AT-SMALL-DATA' if (hit and gap_up) else 'no small-data overfit by the rule (slope reported)'
    else:
        out['verdict'] = 'INCOMPLETE'
    for e in out['sizes'].values():                      # keep the json small: per-recording dicts -> means
        for pt in e.get('points', {}).values():
            for key in list(pt):
                if isinstance(pt[key], dict):
                    pt[key] = float(np.mean(list(pt[key].values()))) if pt[key] else None
    return out


def selftest():
    """1) read_clips reproduces T3/lora_full_f0_p0.json on the real held-out clips (golden check);
    2) T2 with the training side replaced by truth must say OVERFIT; replaced by the held-out-like base calls must not."""
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    ref = read_p(OO + '/T3/lora_full_f0_p0.json')
    scen = sorted({s for s, _ in ref})[:6]
    raw = json.load(open(OO + '/T3/lora_full_f0_p0.json'))
    cd = raw['clips'] if raw['clips'].startswith('/') else OO + '/' + raw['clips']
    P, nf, bad = read_clips(str(Path(cd).parent), 0, scen, expect=dict(lora='/f0/adapter/final', row='LORA_f0'))
    mism = sum(abs(P[q] - ref[q]) > 1e-12 for q in P if q in ref)
    print('selftest 1 golden read: pins', len(P), 'mismatches', mism, 'guard', len(bad), 'PASS' if (mism == 0 and P and not bad) else 'FAIL')
    r = t2(src=lambda K, k, ss, truth, base, held: {q: truth[q] for q in truth if q[0] in ss})
    print('selftest 2a train side = truth ->', r['verdict'], {p: round(v['did'], 3) for p, v in r['points'].items()})
    r = t2(src=lambda K, k, ss, truth, base, held: {q: base[q] for q in base if q[0] in ss})
    print('selftest 2b train side = base  ->', r['verdict'], {p: round(v['did'], 3) for p, v in r['points'].items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tests', default='t2,t2b,t4c,t5,t6'); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    os.makedirs(RES, exist_ok=True)
    res = {}
    for t in a.tests.split(','):
        if t == 't6':
            res[t] = t6(res.get('t2b') or (json.load(open(RES + '/T2b.json')) if os.path.exists(RES + '/T2b.json') else None))
        else:
            res[t] = dict(t2=t2, t2b=t2b, t4c=t4c, t5=t5)[t]()
        json.dump(res[t], open(RES + '/%s.json' % t.upper().replace('T2B', 'T2b').replace('T4C', 'T4c'), 'w'), indent=1, default=str)
        print(t, '->', res[t].get('verdict'), flush=True)


if __name__ == '__main__':
    main()
