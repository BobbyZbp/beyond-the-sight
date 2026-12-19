"""T1 leakage audit (overfit/STEP1_DESIGN.md, written before this ran). CPU only; reads TRAIN recordings and id lists only.
(a) ids: each LoRA adapter's training list vs its held-out fold; T2 draws and T6 subsets inside the training lists; dev, training
    lists vs the TEST id list (ids only, prereg_numbers.json).
(b) layouts: pin x-y positions (world frame, metres; the camera rig is fixed, w2c identical across recordings) at the first
    annotated frame (before first contact) for all 177 TRAIN recordings; Hungarian match, ids ignored; same place = equal pin count
    and every matched pin within 10 mm (the fold file's rule). Also each recording's nearest cross-fold layout distance.
(c) 64-bit DCT pHash (32x32 grey, low 8x8 vs median) of the pin-region crop (projected pin extents + 10 % margin), same frame, each
    of the 4 cameras; cross-fold pairs with Hamming <= 4 are flagged and decided by (b).
PASS = 0 shared ids, 0 cross-fold same-place pairs, 0 cross-fold pHash flags confirmed by (b); otherwise LEAK.
    python ovf_t1.py  ->  overfit/results/T1.json, tables/ovf_t1_nearest.csv
"""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
FOLDS = B + '/data/gs_physics/roles/folds_by_layout_177_minimal.json'
CONV = B + '/deps/gs_physics/converted/bowling/train/'
RAW = B + '/data/gs_physics/raw_extracted/dataset/bowling/'
ROLES = B + '/deps/gs_physics/roles/roles_train.jsonl'
SAME_MM, HAM = 10.0, 4


def layout(s, roles):
    a = np.load(CONV + s.split('/')[-1] + '.npz')
    j = json.load(open(CONV + s.split('/')[-1] + '.json'))
    ids = list(a['object_ids'])
    pins = roles[s]['pins']
    f0 = 0
    col = [ids.index(p) for p in pins]
    V = a['valid'][:, col]
    never = [pins[i] for i in range(len(col)) if not V[:, i].any()]       # pins with no valid pose at all are left out (recorded)
    keep = [i for i in range(len(col)) if V[:, i].any()]
    col = [col[i] for i in keep]; pins = [pins[i] for i in keep]; V = V[:, keep]
    first = [int(np.argmax(V[:, i])) for i in range(len(col))]          # first valid frame per pin (pins rest until contact)
    fc = j['first_contact_frame'] if j['first_contact_frame'] is not None else roles[s].get('first_contact_frame')
    pre = fc is not None and j['frames'][max(first)] < fc
    P = np.array([a['position'][f, c] for f, c in zip(first, col)])
    late = sum(f > f0 for f in first)
    L = {int(k): v for k, v in roles[s]['robust_length_m'].items()}
    return dict(P=P, pre_contact=pre, late_pins=late, never_valid=never, ext=np.array([L[p] for p in pins]), frame=int(j['frames'][f0]), K=a['K'], w2c=a['w2c'],
                cams=j['cameras']['cam_id'], h=j['cameras']['h'], w=j['cameras']['w'])


def match(A, Bp):
    D = np.linalg.norm(A[:, None, :2] - Bp[None, :, :2], axis=2) * 1000.0
    r, c = linear_sum_assignment(D)
    d = D[r, c]
    return float(d.mean()), float(d.max())


def phash(img):
    g = np.asarray(img.convert('L').resize((32, 32), Image.LANCZOS), dtype=float)
    c = dct(dct(g, axis=0, norm='ortho'), axis=1, norm='ortho')[:8, :8]
    return (c > np.median(c)).ravel()


def crop_box(L, ci):
    pts = []
    for p, e in zip(L['P'], L['ext']):
        for ax in range(3):
            for sg in (-0.5, 0.5):
                q = p.copy(); q[ax] += sg * e; pts.append(q)
    X = np.c_[np.array(pts), np.ones(len(pts))] @ L['w2c'][ci].T
    uv = (X[:, :3] / X[:, 2:3]) @ L['K'][ci].T
    uv = uv[:, :2] / uv[:, 2:3]
    x0, y0 = uv.min(0); x1, y1 = uv.max(0)
    mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
    box = [max(0, x0 - mx), max(0, y0 - my), min(L['w'], x1 + mx), min(L['h'], y1 + my)]
    return [int(round(v)) for v in box], bool((X[:, 2] > 0).all())


def main():
    t0 = time.time()
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    S = sorted(fold)
    roles = {r['scene_id']: r for r in map(json.loads, open(ROLES))}
    res = dict(rule='overfit/STEP1_DESIGN.md T1', n_recordings=len(S))
    # (a) ids
    test = json.load(open(B + '/deps/code/rfr-v2-stage0/v3/prereg_numbers.json'))['test']
    test_ids = set(test['authors_test']) | set(test['drawn_from_train'])
    test_num = {t.split('/')[-1] for t in test_ids}
    dev = sorted({o['scene'] for o in json.load(open(OO + '/T2/scores/pins_p8.json'))['pins'] if o['method'] == 'FROZEN'})
    draws = json.load(open(OO + '/overfit/draws.json'))['train_draw']
    ida = {}
    for K in range(5):
        tr = set(open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split())
        ho = {s for s in S if fold[s] == K}
        ida['fold%d' % K] = dict(train=len(tr), heldout=len(ho), shared=sorted(tr & ho), train_is_complement=tr == set(S) - ho,
                                 t2_draw_in_train=set(draws[str(K)]) <= tr, t2_draw_in_heldout=sorted(set(draws[str(K)]) & ho),
                                 train_vs_test_ids=sorted(s for s in tr if s in test_ids or s.split('/')[-1] in test_num))
    for d in sorted(Path(OO + '/jobs/run_ovf_t6').iterdir()):
        K = int(d.name[1]); sub = set(open(d / 'subset_scenes.txt').read().split())
        tr = set(open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split())
        ida['t6_' + d.name] = dict(subset=len(sub), inside_train=sub <= tr, shared_with_heldout=sorted(s for s in sub if fold[s] == K))
    ida['dev_vs_test_ids'] = sorted(s for s in dev if s in test_ids or s.split('/')[-1] in test_num)
    ida['all177_vs_test_ids'] = sorted(s for s in S if s in test_ids or s.split('/')[-1] in test_num)
    n_shared = sum(len(v.get('shared', [])) + len(v.get('t2_draw_in_heldout', [])) + len(v.get('train_vs_test_ids', []))
                   + len(v.get('shared_with_heldout', [])) for v in ida.values() if isinstance(v, dict)) \
        + len(ida['dev_vs_test_ids']) + len(ida['all177_vs_test_ids'])
    bad_flags = [k for k, v in ida.items() if isinstance(v, dict) and (v.get('train_is_complement') is False or v.get('t2_draw_in_train') is False or v.get('inside_train') is False)]
    res['a_ids'] = dict(detail=ida, n_shared=n_shared, structural_failures=bad_flags)
    # (b) layouts
    L = {s: layout(s, roles) for s in S}
    pairs, near = [], {}
    for i, s in enumerate(S):
        best = (1e9, None, None); bmax = 1e9; bmax_eq = 1e9; bpart = None
        for t in S:
            if t == s:
                continue
            mean, mx = match(L[s]['P'], L[t]['P'])
            same = mx <= SAME_MM                                   # every pin of the smaller set within 10 mm (subset layouts count)
            if fold[t] != fold[s] and mean < best[0]:
                best = (mean, mx, t)
            if fold[t] != fold[s]:
                if mx < bmax:
                    bpart = t
                bmax = min(bmax, mx)
                if len(L[s]['P']) == len(L[t]['P']):
                    bmax_eq = min(bmax_eq, mx)
            if t > s and same:
                pairs.append(dict(a=s, b=t, mean_mm=mean, max_mm=mx, equal_counts=len(L[s]['P']) == len(L[t]['P']), cross_fold=fold[s] != fold[t]))
        near[s] = dict(nearest_cross_fold=best[2], mean_mm=best[0], max_mm=best[1], min_cross_fold_max_mm=bmax, closest_partner=bpart, min_cross_fold_max_mm_equal_count=bmax_eq, n_pins=len(L[s]['P']), n_pins_nb=len(L[best[2]]['P']))
    nm = np.array([v['mean_mm'] for v in near.values()]); nx = np.array([v['min_cross_fold_max_mm'] for v in near.values()])
    ne = np.array([v['min_cross_fold_max_mm_equal_count'] for v in near.values()])
    cs = min(S, key=lambda x: near[x]['min_cross_fold_max_mm'])
    res['b_layout'] = dict(closest_cross_fold_pair=dict(a=cs, b=near[cs]['closest_partner'], worst_pin_mm=near[cs]['min_cross_fold_max_mm'], fold_a=fold[cs], fold_b=fold[near[cs]['closest_partner']]), same_place_pairs=pairs, cross_fold_same_place=sum(p['cross_fold'] for p in pairs),
                           nearest_cross_fold_mean_mm=dict(min=float(nm.min()), q05=float(np.percentile(nm, 5)), median=float(np.median(nm)),
                                                           q95=float(np.percentile(nm, 95)), n_below_10=int((nm < 10).sum()), n_below_20=int((nm < 20).sum())),
                           closest_cross_fold_worst_pin_mm=dict(min=float(nx.min()), q05=float(np.percentile(nx, 5)), median=float(np.median(nx)), n_below_15=int((nx < 15).sum()), n_below_20=int((nx < 20).sum())),
                           closest_cross_fold_worst_pin_mm_equal_count=dict(min=float(ne.min()), q05=float(np.percentile(ne, 5)), median=float(np.median(ne)), n_below_15=int((ne < 15).sum()), n_below_20=int((ne < 20).sum())),
                           frames='per pin, its first valid annotated frame (the first annotated frame for most pins); pHash crops use the first annotated frame', n_frame_before_first_contact=sum(L[s]['pre_contact'] for s in S), pins_from_a_later_frame=sum(L[s]['late_pins'] for s in S), pins_never_valid={s: L[s]['never_valid'] for s in S if L[s]['never_valid']},
                           same_place_rule='Hungarian on x-y, ids ignored; every pin of the recording with fewer pins within 10 mm',
                           n_contact_frame_unknown_or_later=[s for s in S if not L[s]['pre_contact']])
    with open(OO + '/tables/ovf_t1_nearest.csv', 'w') as f:
        f.write('scene,fold,nearest_cross_fold,nearest_fold,mean_mm,max_mm,n_pins,n_pins_nearest,min_cross_fold_max_mm,min_cross_fold_max_mm_equal_count\n')
        for s in S:
            v = near[s]
            f.write('%s,%d,%s,%d,%.2f,%.2f,%d,%d,%.2f,%.2f\n' % (s, fold[s], v['nearest_cross_fold'], fold[v['nearest_cross_fold']], v['mean_mm'], v['max_mm'], v['n_pins'], v['n_pins_nb'], v['min_cross_fold_max_mm'], v['min_cross_fold_max_mm_equal_count']))
    # (c) pHash on pin-region crops
    H, crops = {}, {}
    for s in S:
        for ci, cam in enumerate(L[s]['cams']):
            box, front = crop_box(L[s], ci)
            if not front or box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            fn = RAW + '%s/%s/rgb/%05d.jpg' % (s.split('/')[-1], cam, L[s]['frame'])
            H[(s, cam)] = phash(Image.open(fn).crop(box)); crops[(s, cam)] = box
    flags = []
    cams = sorted({c for _, c in H})
    for cam in cams:
        ks = sorted(s for s, c in H if c == cam)
        for i, s in enumerate(ks):
            for t in ks[i + 1:]:
                if fold[s] == fold[t]:
                    continue
                hd = int((H[(s, cam)] != H[(t, cam)]).sum())
                if hd <= HAM:
                    mean, mx = match(L[s]['P'], L[t]['P'])
                    flags.append(dict(a=s, b=t, cam=cam, hamming=hd, mean_mm=mean, max_mm=mx,
                                      confirmed=mx <= SAME_MM))
    allh = [int((H[(s, c)] != H[(t, c)]).sum()) for c in cams for s in sorted(x for x, cc in H if cc == c)[:60]
            for t in sorted(x for x, cc in H if cc == c)[:60] if s < t]
    res['c_phash'] = dict(hashed=len(H), cameras=cams, flagged_cross_fold=len(flags), confirmed=sum(f['confirmed'] for f in flags),
                          flags=flags[:50], hamming_sample_quantiles=dict(q01=float(np.percentile(allh, 1)), q05=float(np.percentile(allh, 5)),
                                                                          median=float(np.median(allh))))
    ok = n_shared == 0 and not bad_flags and res['b_layout']['cross_fold_same_place'] == 0 and res['c_phash']['confirmed'] == 0
    res['verdict'] = 'PASS' if ok else 'LEAK'
    res['seconds'] = time.time() - t0
    Path(OO + '/overfit/results').mkdir(exist_ok=True)
    json.dump(res, open(OO + '/overfit/results/T1.json', 'w'), indent=1, default=str)
    print('T1', res['verdict'], '| ids shared', n_shared, 'structural', bad_flags, '| same-place pairs', len(pairs), 'cross-fold',
          res['b_layout']['cross_fold_same_place'], '| nearest cross-fold mean mm', res['b_layout']['nearest_cross_fold_mean_mm'],
          '| pHash hashed', len(H), 'flagged', len(flags), 'confirmed', res['c_phash']['confirmed'], '| %.0fs' % res['seconds'])


if __name__ == '__main__':
    main()
