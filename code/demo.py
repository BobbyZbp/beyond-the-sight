"""Demo panels (FINAL PROMPT, Dec 12): for 3 TRAIN scenes at +8, camera A at t_return:
real frame | video sample (not run) | teacher (A0) sample | EGB-T sample, drawn with the existing scene-memory film renderer on CPU.

    python demo.py jobs     # pick the members, convert to the export's pose format, golden check, write demo/<scene>/jobs.jsonl
    (then: bash results/render_test/r_film/rider_draw.sh <export dir> poses_registered demo/<scene>/jobs.jsonl demo/<scene>/pics)
    python demo.py panel    # demo/demo_panels.png + demo/demo_panels.json

Member rule (fixed, documented): among the sample's members, count the survivor pins (split 'undecided' at +8) that the harness
rule calls moved; take the weighted median of that count; among members with that count take the one with the largest weight
(ties: lowest index). So the drawn member is a typical one, not a chosen extreme.
Pose conversion: each object's world motion from its labelled t_turn pose (sealed turn pose) to the member's pose,
T = member * turn^-1, is applied to the export's TRUE pose at t_turn. Golden check: the same conversion of the labelled t_return
pose must reproduce the export's TRUE pose at t_return (pins other than object 1, whose TRUE file comes from render's S_v11).
"""
import json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
EX = '/pscratch/sd/b/bobby/rfr_b/deps/viz/export3d_corrected'
SCENES = {'00151': '14', '00001': '00', '00233': '02'}      # two with teacher over-animation of survivors, one without (control)
POINT = 8


def mat(p, q):
    T = np.eye(4); T[:3, :3] = Rot.from_quat(q).as_matrix(); T[:3, 3] = p
    return T


def to_export(T_turn_lab, T_mem_lab, e_turn):
    if e_turn is None:
        return None
    T = T_mem_lab @ np.linalg.inv(T_turn_lab) @ mat(e_turn[:3], e_turn[3:])
    return [*map(float, T[:3, 3]), *map(float, Rot.from_matrix(T[:3, :3]).as_quat())]


def pick(P, Q, w, se, surv_cols):
    w = np.asarray(w, float) / np.sum(w)
    cnt = np.zeros(len(w), int)
    for k in surv_cols:
        y, _, _ = H.outcome(se['turn_position'][k][None], se['turn_quaternion'][k][None], P[:, k], Q[:, k])
        cnt += (np.asarray(y).ravel() > 0)
    o = np.argsort(cnt, kind='stable'); cw = np.cumsum(w[o])
    med = int(cnt[o][np.searchsorted(cw, 0.5)])
    cand = [i for i in range(len(w)) if cnt[i] == med]
    i = max(cand, key=lambda i: (w[i], -i))
    return i, med, cnt


def cmd_jobs():
    pins = json.load(open(OO + '/T2/scores/pins_p8.json'))
    pins = pins['pins'] if isinstance(pins, dict) else pins
    report = {}
    for sc, pc in SCENES.items():
        item = 'bowling__train__scene_%s__L11' % sc
        R = '%s/run_p8_piece%s' % (RC, pc)
        sd = np.load('%s/seen/%s.npz' % (R, item)); se = dict(np.load('%s/sealed/bowling__train__scene_%s.npz' % (R, sc)))
        tt, tr = int(sd['frames'][-1 - POINT]), int(se['return_frame'])
        ed = '%s/scene_%s' % (EX, sc)
        turn = json.load(open(ed + '/poses_registered/turn.json')); true = json.load(open(ed + '/poses_registered/true.json'))
        scene = json.load(open(ed + '/scene.json'))
        if int(turn['t_turn']) != tt or int(turn['t_return']) != tr:
            report[sc] = dict(skipped='export turn %s/%s != curve %d/%d' % (turn['t_turn'], turn['t_return'], tt, tr)); continue
        fi = {int(f): i for i, f in enumerate(true['frames'])}; eids = [int(x) for x in true['object_ids']]
        oids = [int(x) for x in se['object_ids']]
        lab_turn = {o: mat(se['turn_position'][k], se['turn_quaternion'][k]) for k, o in enumerate(oids) if se['turn_valid'][k]}
        # golden check on the truth
        gold = {}
        for k, o in enumerate(oids):
            if o not in eids or o not in lab_turn or not se['return_valid'][k]:
                continue
            e0, e1 = true['pose'][fi[tt]][eids.index(o)], true['pose'][fi[tr]][eids.index(o)]
            if e0 is None or e1 is None:
                continue
            c = to_export(lab_turn[o], mat(se['return_position'][k], se['return_quaternion'][k]), e0)
            gold[o] = (round(1000 * float(np.linalg.norm(np.subtract(c[:3], e1[:3]))), 2),
                       round(float(np.degrees((Rot.from_quat(c[3:]).inv() * Rot.from_quat(e1[3:])).magnitude())), 2))
        bad = {o: v for o, v in gold.items() if o != 1 and (v[0] > 1.0 or v[1] > 1.0)}
        if bad:
            report[sc] = dict(skipped='golden check failed', gold=gold); continue
        surv = {(p['object']) for p in pins if p['method'] == 'A0' and p['scene'].endswith(sc) and p['split'] == 'undecided'}
        surv_cols = [k for k, o in enumerate(oids) if o in surv or str(o) in map(str, surv)]
        sp = {p['object']: dict(split=p['split'], real=p['outcome']) for p in pins if p['method'] == 'A0' and p['scene'].endswith(sc)}
        pp = {m: {p['object']: round(p['p'], 3) for p in pins if p['method'] == m and p['scene'].endswith(sc)} for m in ('A0', 'EGB-T_s0')}
        jobs, info = [], dict(t_turn=tt, t_return=tr, camera=scene['camera_A'], golden_mm_deg=gold, survivor_cols=surv_cols,
                              pins=sp, p_moved=pp)
        jobs.append(dict(name='truth', camera=scene['camera_A'], poses={str(o): true['pose'][fi[tr]][j] for j, o in enumerate(eids)}))
        for name, f in (('A0', '%s/forecasts/A0/%s.npz' % (R, item)), ('EGB-T', '%s/T2/egb/EGB-T_s0/p8/%s.npz' % (OO, item))):
            fc = np.load(f); P, Q, w = np.asarray(fc['position'], float), np.asarray(fc['quaternion'], float), np.asarray(fc['weight'], float)
            i, med, cnt = pick(P, Q, w, se, surv_cols)
            poses = {}
            for k, o in enumerate(oids):
                if o not in eids or o not in lab_turn:
                    continue
                poses[str(o)] = to_export(lab_turn[o], mat(P[i, k], Q[i, k]), true['pose'][fi[tt]][eids.index(o)])
            moved = [o for k, o in enumerate(oids) if o in lab_turn and H.outcome(se['turn_position'][k][None], se['turn_quaternion'][k][None], P[i:i + 1, k], Q[i:i + 1, k])[0][0] > 0]
            jobs.append(dict(name=name, camera=scene['camera_A'], poses=poses))
            info[name] = dict(source=f, member=int(i), weight=float(w[i] / w.sum()), survivors_moved_in_member=med,
                              share_members_moving_any_survivor=float(np.sum((cnt > 0) * w) / w.sum()), moved_in_member=moved)
        os.makedirs('%s/demo/%s' % (OO, sc), exist_ok=True)
        with open('%s/demo/%s/jobs.jsonl' % (OO, sc), 'w') as fh:
            for j in jobs:
                fh.write(json.dumps(j) + '\n')
        report[sc] = info
    json.dump(report, open(OO + '/demo/demo_jobs.json', 'w'), indent=1)
    for sc, v in report.items():
        print(sc, v.get('skipped', ''), {k: v[k] for k in ('A0', 'EGB-T') if k in v}, 'golden', v.get('golden_mm_deg'))


def cmd_panel():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    rep = json.load(open(OO + '/demo/demo_jobs.json'))
    rows = [sc for sc in SCENES if 'skipped' not in rep.get(sc, {'skipped': 1})]
    fig, axs = plt.subplots(len(rows), 4, figsize=(12, 2.4 * len(rows) + 0.6))
    axs = np.atleast_2d(axs)
    cols = ['(a) real frame at return', '(b) video sample', '(c) physics teacher sample', '(d) EGB sample']
    for r, sc in enumerate(rows):
        v = rep[sc]; cam, tr = v['camera'], v['t_return']
        pics = [EX + '/scene_%s/frames/%s_%05d.jpg' % (sc, cam, tr), None,
                OO + '/demo/%s/pics/A0.png' % sc, OO + '/demo/%s/pics/EGB-T.png' % sc]
        for c, f in enumerate(pics):
            ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([])
            if f and os.path.exists(f):
                ax.imshow(Image.open(f))
            else:
                ax.text(0.5, 0.5, 'not run (no GPU)' if c == 1 else 'missing', ha='center', va='center', fontsize=9, transform=ax.transAxes)
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel('scene %s' % sc, fontsize=9)
            if c in (2, 3):
                m = v['A0' if c == 2 else 'EGB-T']
                ax.set_xlabel('member %d: %d survivor pin(s) moved' % (m['member'], m['survivors_moved_in_member']), fontsize=7)
    fig.text(0.01, 0.005, 'Camera A at t_return, look ending at t_turn + 8. Each sample is the typical member (weighted median number of '
             'survivor pins moved). TRAIN recordings, dev set, EXPLORATORY. Source: oov2/demo/demo_jobs.json.', fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OO + '/demo/demo_panels.png', dpi=130)
    print('demo panel written')


if __name__ == '__main__':
    {'jobs': cmd_jobs, 'panel': cmd_panel}[sys.argv[1]]()
