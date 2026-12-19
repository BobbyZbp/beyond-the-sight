"""CARD CS (decision.md C70 E5): run the FROZEN cube port 2 code on another recording list without editing any frozen file.
New file. Written 2026-12-18 before any sealed cube file was opened by anyone; it opens no sealed file by itself.

The frozen modules (cube2_lib, cube2_teacher, cube2_belief, cube2_score) are hard-wired to the development list. This launcher
patches four module attributes IN MEMORY, then runs the frozen module unchanged with runpy:
  cb1_lib.dev_list  -> the active id list (env CUBE2_IDS)      (used by cube2_lib.recordings / nframes / look asserts)
  cb1_lib.kept      -> rows of the active t_turn file (env CUBE2_TTURN), excluded is None, id in the list
  cube2_lib.folds   -> dev mode: the development folds (cube/pins_p2.json 'fold' field, read BEFORE the patch);
                       seal mode: fold -1 for every id (no development fold is excluded: donors = all development recordings;
                       the cube-fitted gate = key '-1' of the all-development fit)
  cube2_lib.P2 / CU / OO -> the run root (env CUBE2_ROOT); so the teacher, belief and score write and read only there.
The tripwire of cb1_lib stays installed (any path containing 'SEALED' or oov2/TEST raises): the run root and the id file must
not contain 'SEALED'; the sealed id file is copied to ROOT/ids.txt by the shell driver after SEAL_OPEN.txt exists.

    python cube2_seal.py mod cube2_teacher run --point 2 --N 1000 --procs 32 [...]     run a frozen module with the patch
    python cube2_seal.py count --point 2                                                   number of usable recordings at +k
    python cube2_seal.py truth --points 2,0,8                                              ROOT/pins_p<k>.json (cube_rows rule)
    python cube2_seal.py xfit-all --point 2 --out FILE       DEVELOPMENT ONLY: the cube-fitted gate on all 108 development
                                                             recordings (key '-1'); refuses unless its per-fold refit equals
                                                             cube/port2/gate_xfit_p<k>.json (coefficients and tau)
Env: CUBE2_SPLIT = dev | seal | sealsim (development ids run with the SEAL rules: fold -1, donors = all other development
recordings, xfit key -1, CLIM from all development rows; a smoke test of the seal-only code path); CUBE2_ROOT; CUBE2_IDS; CUBE2_TTURN.
truth: a copy of cube_rows.items() + main()'s row loop (harness.load / roles / outcome / score_item, d_floor), for the active
ids; fold and p_clim: dev mode = the development fold and CLIM cross-fitted on the stored development rows of the other folds
(reproduces cube/pins_p<k>.json); seal mode = fold -1 and CLIM from ALL stored development rows (no sealed outcome enters CLIM).
"""
import json
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402
import cube2_lib as C  # noqa: E402

H = C.H
DEVCU = '/pscratch/sd/b/bobby/rfr_b/oov2/cube'
SPLIT = os.environ.get('CUBE2_SPLIT', '')
ROOT = os.environ.get('CUBE2_ROOT', '')
IDS = os.environ.get('CUBE2_IDS', '')
TTURN = os.environ.get('CUBE2_TTURN', '')
assert SPLIT in ('dev', 'seal', 'sealsim'), 'CUBE2_SPLIT must be dev, seal or sealsim'
for v in (ROOT, IDS, TTURN):
    assert v and 'SEALED' not in v and '/oov2/TEST' not in v, 'bad path %r' % v
assert os.path.realpath(ROOT) != os.path.realpath(C.P2), 'the run root must not be the development port root'

DEV_IDS = L.dev_list()                                   # read before the patch
DEV_FOLDS = C.folds()                                    # 'fold' field of cube/pins_p2.json, read before the patch
ACTIVE = [l.strip() for l in open(IDS) if l.strip()]
assert len(ACTIVE) == len(set(ACTIVE)) and all(s.startswith('cube_stacks/train/scene_') for s in ACTIVE)
if SPLIT in ('dev', 'sealsim'):
    assert set(ACTIVE) <= set(DEV_IDS), 'dev / sealsim mode: ids must be development ids'
else:
    assert not (set(ACTIVE) & set(DEV_IDS)), 'seal mode: a development id in the sealed list'


def _kept():
    rows = json.load(open(TTURN))['rows']
    act = set(ACTIVE)
    return {r['scene']: r for r in rows if r['excluded'] is None and r['scene'] in act}


L.dev_list = lambda: list(ACTIVE)
L.kept = _kept
C.folds = (lambda: {s: DEV_FOLDS[s] for s in ACTIVE if s in DEV_FOLDS}) if SPLIT == 'dev' else (lambda: {s: -1 for s in ACTIVE})
C.P2 = ROOT
C.CU = ROOT
C.OO = ROOT


def cmd_mod(argv):
    mod = argv[0]
    assert mod in ('cube2_teacher', 'cube2_belief', 'cube2_score'), mod
    sys.argv = [mod + '.py'] + argv[1:]
    runpy.run_module(mod, run_name='__main__', alter_sys=True)   # alter_sys: fork workers find run_item in __main__


def cmd_count(k):
    print(len(C.recordings(k)))


def truth_rows(point):
    floor = 0.0
    try:
        floor = H.d_floor()
    except Exception:
        floor = 0.0
    tt = {r['scene']: r for r in json.load(open(TTURN))['rows']}
    recs = []
    for s in ACTIVE:                                     # cube_rows.items(), for the active list
        r = tt[s]
        if r['excluded'] is not None or r['t_turn_index'] is None:
            continue
        meta, z = H.load(s)
        t = int(r['t_turn_index']); T = len(meta['frames']) - 1
        if t + point >= T:
            continue
        role = H.roles(meta, z)
        P, Q, V = z['position'], z['quaternion'], z['valid'].astype(bool)
        truth = dict(role=role, object_ids=z['object_ids'], turn_valid=V[t], return_valid=V[T],
                     turn_position=P[t], turn_quaternion=Q[t], return_position=P[T], return_quaternion=Q[T])
        vis, visfell, last_p, last_q = {}, {}, P[t].copy(), Q[t].copy()
        for k in range(len(role)):
            vk, vf = False, False
            for i in range(t, t + point + 1):
                if not V[i, k]:
                    continue
                last_p[k], last_q[k] = P[i, k], Q[i, k]
                if i > t:
                    y, _, tl = H.outcome(P[t, k], Q[t, k], P[i, k], Q[i, k])
                    vk = vk or bool(y); vf = vf or bool(tl > H.TILT_DEG)
            vis[k], visfell[k] = vk, vf
        frozen = dict(position=last_p[None], quaternion=last_q[None], weight=np.ones(1))
        fold = C.folds()[s]
        for x in H.score_item(frozen, truth, floor):     # cube_rows.main() row loop
            kk = [int(v) for v in truth['object_ids']].index(x['object'])
            if x['role'] != 2:
                continue
            recs.append(dict(scene=s, fold=fold, object=x['object'], split='visible' if vis[kk] else 'undecided',
                             visfell=visfell[kk], outcome=x['outcome'], fell=x['fell'], p_frozen=x['p'], p_fell_frozen=x['p_fell']))
    dev = json.load(open('%s/pins_p%d.json' % (DEVCU, point)))   # stored development rows (CLIM source)
    for r in recs:                                       # CLIM as cube_rows.main(): other folds' rows (seal: fold -1 = all dev)
        oth = [x for x in dev if x['fold'] != r['fold']]
        und = [x for x in oth if x['split'] == 'undecided']
        nvf = [x for x in oth if not x['visfell']]
        r['p_clim'] = 1.0 if r['split'] == 'visible' else float(np.mean([x['outcome'] for x in und])) if und else 0.0
        r['p_fell_clim'] = 1.0 if r['visfell'] else float(np.mean([x['fell'] for x in nvf])) if nvf else 0.0
    return recs


def cmd_truth(points):
    for k in points:
        out = '%s/pins_p%d.json' % (ROOT, k)
        if os.path.exists(out):
            print('truth +%d exists, kept' % k); continue
        recs = truth_rows(k)
        tmp = out + '.tmp%d' % os.getpid()
        json.dump(recs, open(tmp, 'w'), indent=0)
        os.replace(tmp, out)
        print('truth +%d: %d recordings, %d cubes' % (k, len({r['scene'] for r in recs}), len(recs)), flush=True)


def cmd_xfit_all(k, out):
    """development only: gate_xfit rows exactly as cube2_belief.cmd_gate_xfit, then (a) per-fold refit == stored dev file,
    (b) the all-development fit stored under fold key '-1'."""
    assert SPLIT == 'dev' and set(ACTIVE) == set(DEV_IDS), 'xfit-all runs on the full development list in dev mode'
    import cube2_belief as BB
    tdir = DEVCU + '/port2/teacher/p%d' % k
    pins = {(r['scene'], int(r['object'])): r for r in json.load(open('%s/pins_p%d.json' % (DEVCU, k)))}
    fo = C.folds()
    rows = []
    for s in C.recordings(k):
        f = os.path.join(tdir, BB.item_name(s, k) + '.npz')
        if not os.path.exists(f):
            continue
        g = C.look(s, k)
        rs, _, _, _, _ = BB.pin_rows(g, BB.turn_view(g), np.load(f), k, s, fo[s], g['frames_left'])
        for r in rs:
            p = pins.get((s, r['object']))
            if p is None:
                continue
            r['y'], r['yf'] = float(p['outcome']), float(p['fell'])
            rows.append(r)
    ref = json.load(open(DEVCU + '/port2/gate_xfit_p%d.json' % k))
    md = 0.0
    for f_ in sorted(set(fo.values())):
        g = BB.fit_gate([r for r in rows if r['fold'] != f_])
        R = ref['folds'][str(f_)]
        assert g['tau'] == R['tau'], ('tau differs at fold', f_)
        for c in g['coefs']:
            md = max(md, float(np.abs(np.array(g['coefs'][c]['w']) - np.array(R['coefs'][c]['w'])).max()))
    assert md == 0.0, 'per-fold refit differs from the stored dev xfit gate: %g' % md
    allfit = BB.fit_gate(rows)
    C.jdump(dict(point=k, what='CUBE-METHOD-XFIT gate for the sealed part: fitted on ALL development cube rows (key -1); '
                 'per-fold refit equal to cube/port2/gate_xfit_p%d.json (max coef diff 0, tau equal)' % k,
                 n_rows=len(rows), folds={'-1': allfit}), out)
    print('xfit-all +%d: %d development cube rows; per-fold refit max coef diff %g; written %s' % (k, len(rows), md, out))


def main():
    a = sys.argv[1:]
    if a[0] == 'mod':
        cmd_mod(a[1:])
    elif a[0] == 'count':
        cmd_count(int(a[a.index('--point') + 1]))
    elif a[0] == 'truth':
        cmd_truth([int(x) for x in a[a.index('--points') + 1].split(',')])
    elif a[0] == 'xfit-all':
        cmd_xfit_all(int(a[a.index('--point') + 1]), a[a.index('--out') + 1])
    else:
        raise SystemExit('unknown command %s' % a[0])


if __name__ == '__main__':
    main()
