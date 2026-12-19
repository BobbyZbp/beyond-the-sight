"""G2 (card cards/G2_renderer.md): is the scene-memory film renderer usable for ALL dev recordings, and does the E3 read-out
read rendered GROUND-TRUTH return frames as it reads the real ones?  CPU only, login node, <= 8 processes.

The original exports (deps/viz/export3d_corrected) were made by viz/export_from_v4.py from pkg_harness/*.npz in the old account
(unreadable). Film only reads <export>/scene.json ("scene"), <export>/<turn>/turn.json ("t_turn") and <export>/<turn>/true.json
(poses at t_turn and at the drawn time); the memory itself is built from data/gs_physics (converted + raw_extracted), present for
all 126. Motion = pose(t) @ inv(pose(t_turn)), so the object-frame convention of the pose file cancels: a MINIMAL export with the
converted labels (position, quaternion) is enough.  Missing from rider_draw.sh's v44 environment and replaced here:
  python venv (old account)         -> $B/env/rfr/bin/python
  RFR_SM_CLASS class_shapes.npz     -> rebuilt from the export's scene.json class_shapes (profile, ball radius; 5-decimal rounding)
  RFR_SM_ASSETS (textures, old acc.)-> a stub per scene: <stub>/1/asset.json {"kind": "pin"} (object 1, the red pin, is type
                                       'other' in all 126 converted files; the v29 path then draws it as a class pin); no textures
  track_r/camera_time_offsets.json  -> not used (Film.draw with explicit poses; RFR_CAM_OWN_TIME=0)
  RFR_BALL_AT_FILE                  -> 0 (ball moved by the label motion, convention-free)
  RFR_INPUT_FIXES                   -> 0 (mask_fixes.json points at old-account masks for 00001 camera D; type_fixes 00233/00096 off)

    python g2_render_gt.py check                 # inputs of all 126 dev recordings -> g2/inputs_check.json
    python g2_render_gt.py export <scene..>      # minimal exports -> g2/export/scene_X/{scene.json, poses_gt/{turn,true}.json}
    python g2_render_gt.py golden                # motions of the minimal export vs the 3 existing exports' true.json
    python g2_render_gt.py render <scene..>      # return frame (and with --clip N, N away frames for the cost) -> g2/<scene>/
    python g2_render_gt.py score                 # read-out on real and rendered return frames -> tables/g2_renderer.csv
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
SRC = B + '/deps/code/released-from-rest/src'
RT = B + '/deps/code/released-from-rest/results/render_test'
EX = B + '/deps/viz/export3d_corrected'
G2 = OO + '/g2'
CONV = B + '/data/gs_physics/converted'
TURN = 'poses_gt'


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def sample():
    s = dev_list()[::12]           # every 12th from the first gives 11 scenes; the card says 10: the first 10 are used
    return s[:10]


def short(sc):
    return sc.split('/')[-1]


def labels(sc):
    z = np.load('%s/%s.npz' % (CONV, sc))
    return [int(f) for f in z['frames']], [int(o) for o in z['object_ids']], z['position'], z['quaternion'], z['valid']


def cmd_export(scenes):
    cls = json.load(open(EX + '/scene_00151/scene.json'))['class_shapes']
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    for sc in scenes:
        fr = rr[sc]; tt, tr = int(fr['t_turn']), int(fr['t_return'])
        frames, oids, P, Q, V = labels(sc)
        d = Path(G2) / 'export' / short(sc); (d / TURN).mkdir(parents=True, exist_ok=True)
        keep = [f for f in frames if tt <= f <= tr]
        pose = []
        for f in keep:
            i = frames.index(f)
            pose.append([[*map(float, P[i, k]), *map(float, Q[i, k])] if bool(V[i, k]) else None for k in range(len(oids))])
        json.dump(dict(scene=sc, camera_A=fr['camera'], class_shapes=cls,
                       note='G2 MINIMAL export (oov2/code/g2_render_gt.py): only what r_film.Film reads; poses = converted labels '
                            '(data set object frame; Film uses only pose(t) @ inv(pose(t_turn))). No frames/, no table_plane.'),
                  open(d / 'scene.json', 'w'), indent=1)
        json.dump(dict(t_turn=tt, t_return=tr, frames=keep), open(d / TURN / 'turn.json', 'w'), indent=1)
        json.dump(dict(what='converted labels (position, quaternion x,y,z,w); null where valid is False', frames=keep,
                       object_ids=oids, pose=pose), open(d / TURN / 'true.json', 'w'))
        st = Path(G2) / 'assets_stub' / ('scene_' + short(sc)[-5:]) / '1'; st.mkdir(parents=True, exist_ok=True)
        json.dump(dict(object_id=1, kind='pin', note='G2 stub: type override only (v29 ASSET_PINS path); no texture'),
                  open(st / 'asset.json', 'w'))
        print('export', d, len(keep), 'frames')


def class_npz():
    p = Path(G2) / 'class_shapes_from_export.npz'
    if not p.exists():
        c = json.load(open(EX + '/scene_00151/scene.json'))['class_shapes']
        hr = np.asarray(c['pin']['profile_height_above_base_m_radius_m'], float)
        np.savez(p, pin_h_m=hr[:, 0], pin_r_m=hr[:, 1], pin_height_m=float(c['pin']['height_m']),
                 pin_centroid_h_m=float(c['pin']['centroid_above_base_m']), ball_radius_m=float(c['ball']['radius_m']),
                 note='rebuilt by g2_render_gt.py from export3d_corrected/scene_00151/scene.json class_shapes (5 decimals)')
    return str(p)


def set_env(sc):
    """rider_draw.sh's export lines (v44), read from the file itself, then the G2 replacements."""
    txt = open(RT + '/r_film/rider_draw.sh').read()
    for line in txt.splitlines():
        if line.startswith('export RFR_') and 'RFR_SM_ASSETS' not in line:
            for k, v in re.findall(r'(RFR_[A-Z0-9_]+)=(\S+)', line):
                os.environ[k] = v
    os.environ.update(RFR_SM_CLASS=class_npz(), RFR_SM_ASSETS='%s/assets_stub/scene_%s' % (G2, short(sc)[-5:]),
                      RFR_CAM_OWN_TIME='0', RFR_BALL_AT_FILE='0', RFR_INPUT_FIXES='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, SRC)


def cmd_render(scenes, nclip=0, export_root=None, turn=TURN, tag=''):
    from PIL import Image
    assert len(scenes) == 1, 'one scene per process (RFR_SM_ASSETS is read at import)'
    set_env(scenes[0])
    from rfr.gen3c_bridge import r_film
    for sc in scenes:
        ed = (export_root or (G2 + '/export')) + '/' + short(sc)
        out = Path(G2) / short(sc); out.mkdir(parents=True, exist_ok=True)
        t0 = time.time(); F = r_film.Film(ed, turn); t_init = time.time() - t0
        tj = json.load(open(ed + '/' + turn + '/turn.json')); tr = int(tj['t_return']); tt = int(tj['t_turn'])
        cam = json.load(open(ed + '/scene.json'))['camera_A']
        true = json.load(open(ed + '/' + turn + '/true.json')); frs = [int(f) for f in true['frames']]
        at = lambda f: {int(k): true['pose'][frs.index(f)][j] for j, k in enumerate(true['object_ids'])}
        times = []
        todo = [('render_return' + tag, tr)]
        if nclip:
            away = [f for f in frs if tt < f < tr]
            todo += [('clip%s_%05d' % (tag, f), f) for f in away[:nclip]]
        for name, f in todo:
            t1 = time.time(); img, seen, obj = F.draw(at(f), cam); times.append(time.time() - t1)
            Image.fromarray(img).save(out / (name + '.png'))
            Image.fromarray((seen * 255).astype(np.uint8)).save(out / (name + '_seen.png'))
        rec = dict(scene=sc, camera=cam, t_turn=tt, t_return=tr, init_s=round(t_init, 2), draw_s=[round(x, 2) for x in times],
                   pictures=[n for n, _ in todo], size=list(img.shape), export=ed, turn=turn,
                   env={k: v for k, v in os.environ.items() if k.startswith('RFR_')})
        json.dump(rec, open(out / ('timing%s.json' % tag), 'w'), indent=1)
        print(sc, 'init %.1f s' % t_init, 'draw', rec['draw_s'], flush=True)


def cmd_golden():
    """the minimal export's motions t_turn -> t_return vs the existing exports' true.json (object 1 excluded: render's S_v11)."""
    from scipy.spatial.transform import Rotation as Rot
    mat = lambda p: np.block([[Rot.from_quat(p[3:7]).as_matrix(), np.asarray(p[:3])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    rep = {}
    for s in ('00001', '00151', '00233'):
        sc = 'bowling/train/scene_' + s
        tj = json.load(open('%s/scene_%s/poses_registered/turn.json' % (EX, s))); tt, tr = int(tj['t_turn']), int(tj['t_return'])
        te = json.load(open('%s/scene_%s/poses_registered/true.json' % (EX, s))); fe = [int(f) for f in te['frames']]
        frames, oids, P, Q, V = labels(sc); i0, i1 = frames.index(tt), frames.index(tr)
        r = {}
        for j, o in enumerate(te['object_ids']):
            o = int(o); a, b = te['pose'][fe.index(tt)][j], te['pose'][fe.index(tr)][j]
            k = oids.index(o)
            if o == 1 or a is None or b is None or not (V[i0, k] and V[i1, k]):
                continue
            Me = mat(b) @ np.linalg.inv(mat(a))
            Ml = mat([*P[i1, k], *Q[i1, k]]) @ np.linalg.inv(mat([*P[i0, k], *Q[i0, k]]))
            D = Me @ np.linalg.inv(Ml)
            r[o] = (round(1000 * float(np.linalg.norm(D[:3, 3])), 3), round(float(np.degrees(Rot.from_matrix(D[:3, :3]).magnitude())), 3))
        rep[s] = dict(t_turn=tt, t_return=tr, motion_diff_mm_deg=r)
    json.dump(rep, open(G2 + '/golden_motion.json', 'w'), indent=1)
    print(json.dumps(rep))


def cmd_check():
    """per dev recording: Seq loads (TRAIN guard), raw frames of camera A and of every camera at frames <= t_turn exist, labels valid."""
    sys.path.insert(0, SRC)
    from rfr.gen3c_bridge import gs_cache as g
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    res = {}
    for sc in dev_list():
        fr = rr[sc]; tt, tr = int(fr['t_turn']), int(fr['t_return'])
        try:
            seq = g.Seq(sc)
            frames, oids, P, Q, V = labels(sc)
            raw = g.RAW / 'bowling' / short(sc)
            mem = [f for f in seq.frames if f <= tt]
            miss = [(c, f) for c in seq.cam_ids for f in mem
                    if not ((raw / c / 'rgb' / ('%05d.jpg' % f)).exists() and (raw / c / 'stereo_aligned_depth' / ('%05d.npy' % f)).exists()
                            and (raw / c / 'filtered_segmentation_DAM4SAM' / ('%05d.png' % f)).exists())]
            ret = (raw / fr['camera'] / 'rgb' / ('%05d.jpg' % tr)).exists()
            inv = [o for k, o in enumerate(oids) if not (tt in frames and tr in frames and V[frames.index(tt), k] and V[frames.index(tr), k])]
            res[sc] = dict(ok=not miss and ret and tt in frames and tr in frames, memory_frames=len(mem), cams=len(seq.cam_ids),
                           missing=miss[:5], n_missing=len(miss), return_frame=ret, invalid_label_objects=inv)
        except Exception as e:
            res[sc] = dict(ok=False, error=repr(e)[:300])
    n = sum(v['ok'] for v in res.values())
    json.dump(dict(n_ok=n, n=len(res), scenes=res), open(G2 + '/inputs_check.json', 'w'), indent=1)
    print(n, 'of', len(res), 'have all inputs')


def cmd_score():
    """read-out exactly as ovf_score.read_clips: A = sm.Cam(seq, camera, t_turn) (no RFR_ environment), read(F, A, ids)."""
    import csv
    from PIL import Image
    assert not any(k.startswith('RFR_') for k in os.environ), 'score in a clean environment'
    sys.path.insert(0, RT + '/e3_readout'); sys.path.insert(0, SRC)
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    pins = json.load(open(OO + '/T2/scores/pins_p8.json'))['pins']
    truth = {(p['scene'], int(p['object'])): float(p['outcome']) for p in pins if p['method'] == 'FROZEN'}
    rows, checks, skipped = [], [], {}
    for sc in sample():
        f = Path(G2) / short(sc) / 'render_return.png'
        if not f.exists():
            skipped[sc] = 'not rendered'; continue
        fr = rr['frames'][sc]; ids = sorted(int(k) for k in rr['pins'][sc])
        seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn']); Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
        Fr = np.array(Image.open(f))[..., :3]
        out_r, _ = read(Fr, A, ids); out_real, _ = read(Rf.rgb, A, ids)
        frames, oids, P, Q, V = labels(sc); i0, i1 = frames.index(fr['t_turn']), frames.index(fr['t_return'])
        for k in ids:
            real_json = rr['pins'][sc][str(k)]
            # reproduction check of readout_real.json on the real frame (same process, same reader)
            if k in out_real:
                checks.append(dict(scene=sc, object=k, json_moved=bool(real_json['moved']), here_moved=not out_real[k]['stayed'],
                                   json_frac=real_json.get('frac'), here_frac=out_real[k]['frac']))
            vk = bool(V[i0, oids.index(k)] and V[i1, oids.index(k)]) if k in oids else False
            rows.append(dict(scene=sc, object=k, truth=truth.get((sc, k)), real_call=int(bool(real_json['moved'])),
                             render_call=(int(not out_r[k]['stayed']) if k in out_r else None),
                             render_frac=(round(out_r[k]['frac'], 4) if k in out_r else None), label_valid=int(vk)))
    Path(OO + '/tables').mkdir(exist_ok=True)
    with open(OO + '/tables/g2_renderer.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['scene', 'object', 'truth', 'real_call', 'render_call', 'render_frac', 'label_valid'])
        w.writeheader(); [w.writerow(r) for r in rows]
    same = [r for r in rows if r['truth'] is not None and r['render_call'] is not None and r['label_valid']]
    a_real = float(np.mean([r['real_call'] == r['truth'] for r in same])) if same else None
    a_rend = float(np.mean([r['render_call'] == r['truth'] for r in same])) if same else None
    n_sc = len({r['scene'] for r in rows})
    verdict = ('INCONCLUSIVE (%d of 10 recordings rendered)' % n_sc if n_sc < 10 else
               ('PASS' if abs(a_rend - a_real) <= 0.05 else 'FAIL'))
    agree_render_real = float(np.mean([r['render_call'] == r['real_call'] for r in same])) if same else None
    rep = dict(rule='PASS if |agreement-with-truth rendered - real| <= 0.05 on the same objects (10 recordings)', scenes_rendered=n_sc,
               objects_compared=len(same), agree_truth_real=a_real, agree_truth_render=a_rend,
               diff=(None if a_real is None else a_rend - a_real), verdict=verdict, render_vs_real_call_agreement=agree_render_real,
               excluded=dict(no_truth=sum(r['truth'] is None for r in rows), not_read_on_render=sum(r['render_call'] is None for r in rows),
                             label_invalid=sum(not r['label_valid'] for r in rows)),
               truth_moved=sum(r['truth'] == 1 for r in same),
               confusion_render=dict(tp=sum(r['render_call'] == 1 and r['truth'] == 1 for r in same), fp=sum(r['render_call'] == 1 and r['truth'] == 0 for r in same),
                                     fn=sum(r['render_call'] == 0 and r['truth'] == 1 for r in same), tn=sum(r['render_call'] == 0 and r['truth'] == 0 for r in same)),
               confusion_real=dict(tp=sum(r['real_call'] == 1 and r['truth'] == 1 for r in same), fp=sum(r['real_call'] == 1 and r['truth'] == 0 for r in same),
                                   fn=sum(r['real_call'] == 0 and r['truth'] == 1 for r in same), tn=sum(r['real_call'] == 0 and r['truth'] == 0 for r in same)),
               readout_real_reproduced=dict(n=len(checks), moved_equal=sum(c['json_moved'] == c['here_moved'] for c in checks),
                                            max_frac_diff=max([abs(c['json_frac'] - c['here_frac']) for c in checks if c['json_frac'] is not None] or [None])),
               skipped=skipped)
    json.dump(rep, open(G2 + '/g2_summary.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'check':
        cmd_check()
    elif a[0] == 'export':
        cmd_export([s if '/' in s else 'bowling/train/' + s for s in a[1:]] or sample())
    elif a[0] == 'golden':
        cmd_golden()
    elif a[0] == 'render':
        nclip = 0
        if '--clip' in a:
            i = a.index('--clip'); nclip = int(a[i + 1]); a = a[:i] + a[i + 2:]
        er = None; turn = TURN; tag = ''
        if '--existing' in a:                      # draw from the old export (deps/viz/export3d_corrected, poses_registered) to compare
            a.remove('--existing'); er = EX; turn = 'poses_registered'; tag = '_oldexport'
        cmd_render([s if '/' in s else 'bowling/train/' + s for s in a[1:]], nclip, er, turn, tag)
    elif a[0] == 'score':
        cmd_score()
