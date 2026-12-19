"""T8 C (decision.md C65): assemble the post-fix development result inputs in the DEVELOPMENT LAYOUT that code/results_r123.py reads,
in a NEW data root ($OO/devfix/oo), from the recomputation roots of jobs/bts_devfix.sh. New file; changes nothing existing; never
overwrites (every target must be absent). CPU, one process. Computes NO score (it copies read-out calls, links files, writes
feature rows and the A0FIX rule-gate samples; results_r123.py scores later, by the scorer).

    BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 python devfix_assemble.py nlist  --out $OO/devfix/prefix_inputs.sha256.json
    BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 python devfix_assemble.py build  --df $OO/devfix [--recordings-file F] [--points 0,2,8]

Physics-derived inputs (P), rebuilt (inputs root = BTS_DEV_RUNS, recorded in MANIFEST_devfix.json and in every json written here):
  sys/belief3/features_A0_p{k}.json      egb.features('A0') + egb.crossfit (the dev gate rows; cross-fitted by layout fold)
  sys/features_A0FIX_p{k}.json           egb.features('A0FIX') + egb.crossfit (rows / columns for the A0FIX rule gate)
  sys/belief3/{SYS,SYS-C,SYSM,SYSMW}/p{k}/<item>_K4.npz, sys/naive/p{k}/..., sys/belief2/RULEGATE_A0/p{k}/...
                                         links to devfix/fold{f}/belief/<ROW>/p{k}/ (test_pipeline.py belief, gate fitted on the
                                         other four folds = the dev cross-fit; test_pipeline compare showed these equal the dev files)
  sys/belief2/RULEGATE/p{k}/<item>_K4.npz  code/sys_rulegate.build (unchanged function) on the new A0FIX ensembles
  T3r4/T0_SYS_p{k}.json (future 1 = T0_SYSM sample 0), T3r4/T0_NAIVE_p{k}.json (samples 0-3), T3r4_s4/SYSM_F_p{k}.json /
  SYSM_FA_p{k}.json (futures 2-4; absent = moved vector repeats an earlier future, as t0m_batch.absent_futures),
  sys/t0/SYSM/ABSENT.json                merged from devfix/fold{f}/read/T0_*_p{k}.json (read-out v4 calls of the new pictures)
Not physics-derived (N): linked to the existing files, each sha256 equal to the reference list written by `nlist` (T8, before any
recomputation): truth pins, T3 sets, the video / real-frame / frozen-video read files, audit shares, final audit.
PRE-FIX (not recomputed, labelled): CV750_SYS / CV750_NAIVE (render-LoRA of SYS / naive samples: GPU-rendered from sampled states).
"""
import argparse
import hashlib
import json
import os
import sys
import time

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
CODE = OO + '/code'
sys.path.insert(0, CODE)
POINTS = (0, 2, 8)
PRE_FIX = ['T3r4_s4/CV750_SYS_p{k}.json', 'T3r4_s4/CV750_NAIVE_p{k}.json']
N_FILES = (['T2/scores/pins_p{k}.json', 'T3/readout_real.json', 'T3/video_s012_p{k}.json'] +
           ['T3/lora_full_f%d_p{k}.json' % f for f in range(5)] +
           ['T3r4/%s_p{k}.json' % n for n in ('BASE', 'FROZEN_VIDEO', 'LORA_D', 'P1', 'P2', 'P3', 'VACE14B', 'COGVX5BI2V', 'WANI2V14B', 'T0_GT')] +
           ['T3r4_s4/%s_p{k}.json' % n for n in ('BASE_S3', 'P1_S1', 'P2_S1', 'P3_S1', 'VACE14B', 'LTXV', 'LTXV_P2B', 'LTXV_S23', 'COSMOS2B',
                                                 'CV750_GT')] +
           ['tables/blind_audit_shares.csv', 'tables/blind_frame_classes.csv', 'tables/rv2_audit_shares.csv'])
N_DIRS = ['probes/final_audit']
BELIEF = {'SYS': 'sys/belief3/SYS', 'SYS-C': 'sys/belief3/SYS-C', 'SYSM': 'sys/belief3/SYSM', 'SYSMW': 'sys/belief3/SYSMW',
          'NAIVE': 'sys/naive', 'RULEGATE_A0': 'sys/belief2/RULEGATE_A0'}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def n_paths(points):
    out = []
    for f in N_FILES + PRE_FIX:
        for k in (points if '{k}' in f else [None]):
            r = f.format(k=k) if k is not None else f
            if os.path.exists(OO + '/' + r) and r not in out:
                out.append(r)
    for d in N_DIRS:
        for root, _, fs in os.walk(OO + '/' + d):
            out += sorted(os.path.relpath(os.path.join(root, x), OO) for x in fs)
    return out


def cmd_nlist(a):
    pts = [int(x) for x in a.points.split(',')]
    ref = {r: sha(OO + '/' + r) for r in n_paths(pts)}
    with open(a.out, 'x') as fh:
        json.dump(dict(written=time.strftime('%F %T'), what='sha256 of the non-physics (and pre-fix render-LoRA) inputs of the '
                       'development tables, taken by T8 before any recomputation', files=ref), fh, indent=0)
    print('nlist: %d files -> %s' % (len(ref), a.out))


def xdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'x') as fh:
        json.dump(obj, fh, indent=0)


def xlink(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(src, dst)                                # FileExistsError if present: never overwritten


def cmd_build(a):
    import numpy as np
    import egb as E
    runs = os.environ.get('BTS_DEV_RUNS')
    assert runs and E.DEV_RUNS == runs and runs != E.RC, 'set BTS_DEV_RUNS to the fixed inputs root (egb.DEV_RUNS %s)' % E.DEV_RUNS
    DF = os.path.abspath(a.df); D = DF + '/oo'
    pts = [int(x) for x in a.points.split(',')]
    if os.path.exists(D + '/MANIFEST_devfix.json'):
        raise SystemExit('refusing: %s/MANIFEST_devfix.json exists' % D)
    man = dict(inputs_root=runs, written=time.strftime('%F %T'), points=pts, physics={}, linked={}, pre_fix={}, problems=[])
    folds = sorted(d for d in os.listdir(DF) if d.startswith('fold') and os.path.isdir(DF + '/' + d))
    # ---- (N) links, each checked against the T8 reference sha256 list
    ref = json.load(open(DF + '/prefix_inputs.sha256.json'))['files']
    for r in n_paths(pts):
        h = sha(OO + '/' + r)
        tag = 'pre_fix' if any(r == p.format(k=k) for p in PRE_FIX for k in pts) else 'linked'
        if ref.get(r) != h:
            man['problems'].append('%s: sha256 differs from the T8 reference list' % r)
        if not os.path.lexists(D + '/' + r):
            xlink(OO + '/' + r, D + '/' + r)
        man[tag][r] = dict(sha256=h, equal_to_reference=ref.get(r) == h)
    # ---- (P) beliefs: links to the fold roots
    item_of = {}
    for f in folds:
        idx = json.load(open('%s/%s/index.json' % (DF, f)))
        for k in pts:
            for s, it in idx['targets'][str(k)].items():
                item_of[(s, k)] = it['item']
                for row, dd in BELIEF.items():
                    src = '%s/%s/belief/%s/p%d/%s_K4.npz' % (DF, f, row, k, it['item'])
                    xlink(src, '%s/%s/p%d/%s_K4.npz' % (D, dd, k, it['item']))
                    man['physics']['%s/p%d/%s_K4.npz' % (dd, k, it['item'])] = dict(src=src, sha256=sha(src))
    n_rec = len({s for s, _ in item_of})
    # ---- (P) feature rows (gate cross-fitted by layout fold) for A0 and A0FIX
    for k in pts:
        for teacher, out in (('A0', 'sys/belief3/features_A0_p%d.json'), ('A0FIX', 'sys/features_A0FIX_p%d.json')):
            its, rows = E.features(teacher, k, False)
            coefs = E.crossfit(rows)
            xdump(dict(teacher=teacher, point=k, inputs_root=runs, set_hash=E.set_hash(its), n_pins=len(rows), coefs=coefs, rows=rows,
                       folds_file=E.FOLDS, source='code/devfix_assemble.py (egb.features + egb.crossfit)'), D + '/' + out % k)
            man['physics'][out % k] = dict(sha256=sha(D + '/' + out % k))
            print('features %s +%d: %d pins' % (teacher, k, len(rows)), flush=True)
    # ---- (P) A0FIX rule gate (sys_rulegate.build, unchanged, data root redirected to D)
    import sys_rulegate as RG
    RG.OO = D
    for k in pts:
        RG.build(k)
        for fn in sorted(os.listdir('%s/sys/belief2/RULEGATE/p%d' % (D, k))):
            man['physics']['sys/belief2/RULEGATE/p%d/%s' % (k, fn)] = dict(sha256=sha('%s/sys/belief2/RULEGATE/p%d/%s' % (D, k, fn)))
    # ---- (P) read-out v4 calls of the new scene-memory pictures, merged over the folds, in the dev read-file format
    absent = {}
    for k in pts:
        rd = {row: {} for row in ('T0_SYSM', 'T0_NAIVE')}
        real = {}
        for f in folds:
            for row in rd:
                d = json.load(open('%s/%s/read/%s_p%d.json' % (DF, f, row, k)))
                assert d['readout'] == 'v4' and d['row'] == row
                rd[row].update(d['by_sample_id']); real.update(d['real'])
        ab = {}
        for (s, kk), item in item_of.items():
            if kk != k:
                continue
            fl = [f for f in folds if os.path.exists('%s/%s/belief/SYSM/p%d/%s_K4.npz' % (DF, f, k, item))][0]
            M = np.asarray(np.load('%s/%s/belief/SYSM/p%d/%s_K4.npz' % (DF, fl, k, item))['moved'])
            a_ = [j for j in range(1, 4) if any((M[j] == M[i]).all() for i in range(j))]     # = t0m_batch.absent_futures
            if a_:
                ab[s] = [j + 1 for j in a_]
        absent['p%d' % k] = ab
        def per(row, ids):
            return {x: [v[str(i)] for i in ids] for x, v in rd[row].items() if all(str(i) in v for i in ids)}
        meta = dict(readout='v4', inputs_root=runs, point=k, real=real, source='devfix fold roots read/ (test_pipeline.py read, readout4 %s)' %
                    sha(CODE + '/readout4.py')[:8])
        xdump(dict(meta, row='T0_SYS', seeds=['0'], what='method future 1 picture (T0_SYSM sample 0 = SYS sample 0)', per_sample=per('T0_SYSM', [0])),
              '%s/T3r4/T0_SYS_p%d.json' % (D, k))
        xdump(dict(meta, row='T0_NAIVE', seeds=['0', '1', '2', '3'], per_sample=per('T0_NAIVE', [0, 1, 2, 3])), '%s/T3r4/T0_NAIVE_p%d.json' % (D, k))
        full = {x: v for x, v in per('T0_SYSM', [1, 2, 3]).items() if x.rsplit('|', 1)[0] not in ab}
        xdump(dict(meta, row='SYSM_F', seeds=['1', '2', '3'], per_sample=full), '%s/T3r4_s4/SYSM_F_p%d.json' % (D, k))
        labels = {s: [str(j) for j in (1, 2, 3) if j + 1 not in a_] for s, a_ in ab.items()}
        part = {x: [rd['T0_SYSM'][x][j] for j in labels[x.rsplit('|', 1)[0]]] for x in rd['T0_SYSM'] if x.rsplit('|', 1)[0] in labels
                and all(j in rd['T0_SYSM'][x] for j in labels[x.rsplit('|', 1)[0]])}
        xdump(dict(meta, row='SYSM_FA', labels=labels, per_sample=part), '%s/T3r4_s4/SYSM_FA_p%d.json' % (D, k))
        for fn in ('T3r4/T0_SYS_p%d.json', 'T3r4/T0_NAIVE_p%d.json', 'T3r4_s4/SYSM_F_p%d.json', 'T3r4_s4/SYSM_FA_p%d.json'):
            man['physics'][fn % k] = dict(sha256=sha(D + '/' + fn % k))
    xdump(dict(rule='absent = future (1-based) whose moved vector equals an earlier future (as t0m_batch.absent_futures)', inputs_root=runs,
               n_recordings={k: len(v) for k, v in absent.items()}, absent=absent), D + '/sys/t0/SYSM/ABSENT.json')
    os.makedirs(D + '/logs', exist_ok=True)
    man['n_recordings'] = n_rec
    man['not_recomputed'] = dict(pre_fix=sorted(man['pre_fix']), note='render-LoRA ablation rows CV750_SYS / CV750_NAIVE (GPU, from sampled '
                                 'states) are linked unchanged and must be labelled PRE-FIX; T0_SYS samples 1-3 (old sampler pictures, '
                                 'golden-only row T0_SYS_012) are not rebuilt')
    xdump(man, D + '/MANIFEST_devfix.json')
    print('assembled %s: %d recordings, %d physics files, %d linked (N), %d pre-fix; problems %s' % (
        D, n_rec, len(man['physics']), len(man['linked']), len(man['pre_fix']), man['problems']))
    if man['problems']:
        raise SystemExit('assemble: %d problems (see MANIFEST_devfix.json)' % len(man['problems']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('nlist', 'build'))
    ap.add_argument('--out', default=OO + '/devfix/prefix_inputs.sha256.json')
    ap.add_argument('--df', default=OO + '/devfix')
    ap.add_argument('--points', default='0,2,8')
    a = ap.parse_args()
    {'nlist': cmd_nlist, 'build': cmd_build}[a.cmd](a)
