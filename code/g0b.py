"""G0b: survivor pins at +8 (the 611 of the official curve): is the t_return label pose valid, and does it agree with
the four-mask fit within 2 cm and 45 deg? Method = DATA's end_labels.py (render's frozen v40 s_fit.refine against the four
DAM4SAM masks; offset label->body fitted at t_turn while the pin stands; at t_return refine from the label-implied body).

    PYTHONPATH=/pscratch/sd/r/olduser/rfr/render_worktrees/rfr-render-869e4bb/src python g0b.py <shard i/n> [--quick]
    python g0b.py summarize
Resumable: one JSON per recording in oov2/T3/g0b/. Writes tables/g0b.csv and logs/g0b.json on summarize.
"""
import json, os, sys, hashlib, math
import numpy as np

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
OUT = OO + '/T3/g0b/'
S = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE/'
CONV = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/converted/bowling/train/'
CURVE8 = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/CURVE_CORRECTED/curve_corrected_p8.json'
os.makedirs(OUT, exist_ok=True)


def survivors():
    d = json.load(open(CURVE8))
    by = {}
    for r in d['pins']:
        if r['method'] == 'FROZEN' and r['split'] == 'undecided':
            by.setdefault(r['scene'], []).append((int(r['object']), r['outcome'], r['fell']))
    return by


def summarize():
    by = survivors()
    rows = []
    for sc in sorted(by):
        fn = OUT + sc.split('/')[-1] + '.json'
        if not os.path.exists(fn):
            print('MISSING', sc); continue
        rows += json.load(open(fn))['pins']
    n = len(rows)
    valid = [r for r in rows if r['valid_return']]
    fitted = [r for r in valid if r.get('move_mm') is not None]
    agree = [r for r in fitted if r['move_mm'] <= 20 and r['axis_turn_deg'] <= 45]
    rate = lambda R: sum(r['outcome'] for r in R) / len(R) if R else float('nan')
    share = len(agree) / n
    vr = rate(agree)
    ok1 = share >= 0.95
    ok2 = abs(vr - 0.031) <= 0.01
    res = dict(n_pins=n, n_recordings=len({r['scene'] for r in rows}), valid=len(valid), fitted=len(fitted), agree=len(agree),
               share_agree=share, real_rate_all=rate(rows), real_rate_valid_flag=rate(valid), real_rate_valid_and_agree=vr,
               left_out=dict(turn_fit=sum(1 for r in valid if r.get('left_out', '').startswith('turn')),
                             no_mask=sum(1 for r in valid if r.get('left_out', '').startswith('no mask'))),
               move_mm_median_p90=[float(np.median([r['move_mm'] for r in fitted])), float(np.percentile([r['move_mm'] for r in fitted], 90))] if fitted else None,
               turn_deg_median_p90=[float(np.median([r['axis_turn_deg'] for r in fitted])), float(np.percentile([r['axis_turn_deg'] for r in fitted], 90))] if fitted else None,
               disagree=[(r['scene'][-5:], r['object'], r['move_mm'], r['axis_turn_deg'], r['outcome']) for r in fitted if not (r['move_mm'] <= 20 and r['axis_turn_deg'] <= 45)],
               pass_share=ok1, pass_rate=ok2, G0b='PASS' if (ok1 and ok2) else 'FAIL')
    json.dump(res, open(OO + '/logs/g0b.json', 'w'), indent=1)
    with open(OO + '/tables/g0b.csv', 'w') as f:
        f.write('quantity,value,source\n')
        for k in ('n_pins', 'n_recordings', 'valid', 'fitted', 'agree', 'share_agree', 'real_rate_all', 'real_rate_valid_flag', 'real_rate_valid_and_agree', 'G0b'):
            f.write('%s,%s,%s\n' % (k, res[k], 'oov2/T3/g0b/*.json (code/g0b.py)'))
    print(json.dumps({k: v for k, v in res.items() if k != 'disagree'}, indent=1))
    print('disagree (scene, object, mm, deg, outcome):', res['disagree'][:40])


def main():
    from scipy.spatial.transform import Rotation
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm, s_fit
    cls = dict(np.load('/pscratch/sd/r/olduser/rfr/render_worktrees/rfr-render-869e4bb/results/render_test/s_class/class_shapes.npz'))
    C_H = float(cls['pin_centroid_h_m'])
    trow = {r['scene']: r for r in json.load(open(S + 'tturn_candidate.json'))['rows']}

    def label_T(p, q):
        T = np.eye(4); T[:3, :3] = Rotation.from_quat(q).as_matrix(); T[:3, 3] = p; return T

    def body_from_label(p, q):
        T = np.eye(4); T[:3, :3] = Rotation.from_quat(q).as_matrix(); T[:3, 3] = np.array(p) - C_H * T[:3, 2]; return T

    by = survivors()
    scenes = sorted(by)
    assert all('/train/' in s for s in scenes)
    print('survivor recordings', len(scenes), 'pins', sum(len(v) for v in by.values()),
          'hash', hashlib.sha256('\n'.join(scenes).encode()).hexdigest()[:16], flush=True)
    si, sn = [int(x) for x in sys.argv[1].split('/')]
    todo = [s for n, s in enumerate(scenes) if n % sn == si]
    if '--quick' in sys.argv:
        todo = todo[:2]
    for sc in todo:
        fn = OUT + sc.split('/')[-1] + '.json'
        if os.path.exists(fn):
            continue
        r = trow[sc]; z = np.load(CONV + sc.split('/')[-1] + '.npz')
        ids = [int(i) for i in z['object_ids']]; fr = [int(f) for f in z['frames']]
        kt, kr = fr.index(r['t_turn_frame']), fr.index(r['t_return_frame'])
        seq = g.Seq(sc)
        vt = {cm: sm.Cam(seq, cm, fr[kt]) for cm in sorted(seq.cam_ids)}
        vr = {cm: sm.Cam(seq, cm, fr[kr]) for cm in sorted(seq.cam_ids)}
        out = []
        for o, outcome, fell in by[sc]:
            k = ids.index(o)
            rec = dict(scene=sc, object=o, outcome=outcome, fell=fell, valid_turn=bool(z['valid'][kt, k]), valid_return=bool(z['valid'][kr, k]))
            if rec['valid_turn'] and rec['valid_return']:
                Lt = label_T(z['position'][kt, k], z['quaternion'][kt, k]); Lr = label_T(z['position'][kr, k], z['quaternion'][kr, k])
                B0, ot0, ot1 = s_fit.refine(body_from_label(z['position'][kt, k], z['quaternion'][kt, k]), 'pin', [(V, V.ids == o) for V in vt.values()], cls)
                if ot0 is None or ot1 < 0.6:
                    rec['left_out'] = 'turn fit overlap %s' % (None if ot1 is None else round(float(ot1), 3))
                else:
                    Bimp = Lr @ (np.linalg.inv(Lt) @ B0)
                    Bref, b0, b1 = s_fit.refine(Bimp, 'pin', [(V, V.ids == o) for V in vr.values()], cls)
                    if b0 is None:
                        rec['left_out'] = 'no mask at the return'
                    else:
                        ci = Bimp[:3, :3] @ np.array([0, 0, C_H]) + Bimp[:3, 3]; cr = Bref[:3, :3] @ np.array([0, 0, C_H]) + Bref[:3, 3]
                        rec.update(turn_overlap=round(float(ot1), 3), return_overlap_label=round(float(b0), 3), return_overlap_refined=round(float(b1), 3),
                                   move_mm=round(1000 * float(np.linalg.norm(cr - ci)), 1),
                                   axis_turn_deg=round(float(np.degrees(np.arccos(np.clip(Bimp[:3, 2] @ Bref[:3, 2], -1, 1)))), 1))
            out.append(rec)
            print(sc[-5:], o, {k: v for k, v in rec.items() if k not in ('scene',)}, flush=True)
        json.dump({'recording': sc, 't_turn': fr[kt], 't_return': fr[kr], 'pins': out}, open(fn, 'w'), indent=1)
    if '--quick' not in sys.argv:
        open(OUT + 'DONE_%d_of_%d' % (si, sn), 'w').write('done\n')
    print('SHARD_DONE', si, sn)


if __name__ == '__main__':
    summarize() if sys.argv[1] == 'summarize' else main()
