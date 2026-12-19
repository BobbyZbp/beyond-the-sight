"""Failure-case panels (P1.5c), selected by report/failure_cases_rule.md (rule 21:54 ET, addendum 22:26 ET; both written before
any panel was drawn). One row per failure type; columns: real camera-A frame at t_return | generated frame of the chosen video
seed | A0 member (top-down) | named row member (top-down).
  python failure_panels.py            -> report/fig_failures.png/.pdf, report/failure_cases.json
A type whose inputs are not scored yet (video +0) is listed as pending in the json and left out of the figure."""
import json, os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
sys.path.insert(1, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src')
sys.path.insert(2, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(3, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
from v3 import harness as H  # noqa: E402
import score as S  # noqa: E402   (runs_items: item, sealed and forecast paths per scene)
from demo import pick  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CL = OO + '/jobs/run_video/clips'
RR = json.load(open(OO + '/T3/readout_real.json'))


def pins(point):
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    t = {(o['scene'], o['object']): o for o in P if o['method'] == 'FROZEN'}
    p = {}
    for o in P:
        if o['method'] in ('A0', 'STEPB2M', 'VIDEO'):
            p.setdefault(o['method'], {})[(o['scene'], o['object'])] = o['p']
    return t, p


def lower_median(cands):
    """cands: list of (loss, scene); the lower median by loss, ties by recording id"""
    c = sorted(cands)
    return c[(len(c) - 1) // 2] if c else None


def select():
    sel, info = {}, {}
    t8, p8 = pins(8)
    for typ, row in ((1, 'A0'), (2, 'STEPB2M')):
        loss = {}
        for (s, k), o in t8.items():
            q = p8[row].get((s, k))
            if o['split'] == 'undecided' and o['outcome'] == 0 and q is not None and q >= 0.5:
                loss[s] = loss.get(s, 0.0) + (q - 0) ** 2
        m = lower_median([(v, s) for s, v in loss.items()])
        sel[typ] = dict(point=8, scene=m[1], loss=m[0], n_candidates=len(loss), row=row)
    # 5: control
    rec = {}
    for (s, k), o in t8.items():
        if o['split'] != 'undecided':
            continue
        ok = o['outcome'] == 0 and all(p8[r].get((s, k), 0.0) < 0.5 for r in ('A0', 'STEPB2M')) and \
            ((s, k) not in p8.get('VIDEO', {}) or p8['VIDEO'][(s, k)] < 0.5)
        rec[s] = rec.get(s, True) and ok
    good = sorted(s for s, v in rec.items() if v)
    sel[5] = dict(point=8, scene=good[(len(good) - 1) // 2] if good else None, loss=None, n_candidates=len(good), row='control')
    # 3 and 4 need +0
    if os.path.exists(OO + '/T3/video_p0.json'):
        t0, p0 = pins(0)
        loss = {}
        for (s, k), o in t0.items():
            q = p0.get('VIDEO', {}).get((s, k)); rr = RR['pins'].get(s, {}).get(str(k))
            if o['outcome'] == 1 and q is not None and q < 0.5 and rr is not None and rr['moved']:
                loss[s] = loss.get(s, 0) + 1
        m = lower_median([(v, s) for s, v in loss.items()])
        sel[3] = dict(point=0, scene=m[1], loss=m[0], n_candidates=len(loss), row='VIDEO')
    else:
        info[3] = 'pending: video +0 row not scored'
    J = json.load(open(OO + '/T2/scores/joint_p0.json'))['rows']
    ex = {s: J['EGB-L_s0'][s]['es'] - J['STEPB2M'][s]['es'] for s in J['EGB-L_s0'] if s in J['STEPB2M'] and J['EGB-L_s0'][s]['es'] > J['STEPB2M'][s]['es']}
    m = lower_median([(v, s) for s, v in ex.items()])
    sel[4] = dict(point=0, scene=m[1], loss=m[0], n_candidates=len(ex), row='EGB-L_s0')
    return sel, info


def video_seed(point, scene, rowp):
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    fr = RR['frames'][scene]; pk = sorted(int(k) for k in RR['pins'][scene])
    A = sm.Cam(g.Seq(scene), fr['camera'], fr['t_turn'])
    best = None
    for j in range(8):
        f = '%s/p%d/%s/seed%d/readout_frame.png' % (CL, point, scene.replace('/', '__'), j)
        if not os.path.exists(f.replace('readout_frame.png', 'FINISHED')):
            continue
        F = np.array(Image.open(f))[..., :3]
        out, _ = read(F, A, pk)
        cost = sum(abs(float(not out[k]['stayed']) - rowp.get((scene, k), 0.0)) for k in out)
        if best is None or cost < best[0]:
            best = (cost, j, f)
    return best


def topdown(ax, se, P, Q, i, title):
    oids = [int(x) for x in se['object_ids']]
    for k, o in enumerate(oids):
        if not se['turn_valid'][k]:
            continue
        tp = se['turn_position'][k]
        ax.plot(tp[0], tp[1], 'o', ms=9, mfc='none', mec='0.6', mew=1.2)
        if se['return_valid'][k]:
            rp = se['return_position'][k]; ax.plot(rp[0], rp[1], 'x', color='k', ms=6, mew=1.2)
        y, d, tilt = H.outcome(se['turn_position'][k][None], se['turn_quaternion'][k][None], P[i:i + 1, k], Q[i:i + 1, k])
        c = 'tab:red' if y[0] > 0 else 'tab:blue'
        ax.plot(P[i, k, 0], P[i, k, 1], '^' if tilt[0] > 45 else 's', color=c, ms=5)
    ax.set_aspect('equal'); ax.set_title(title, fontsize=8); ax.tick_params(labelsize=6)


def main():
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    sel, info = select()
    rows = [t for t in (1, 2, 3, 4, 5) if t in sel and sel[t]['scene']]
    names = {1: '(1) teacher over-animates a settled pin, +8', 2: '(2) learned rollout over-animates, +8',
             3: '(3) video under-animates a mover, +0', 4: '(4) calibration hurts the joint sample, +0', 5: '(5) control: all rows right, +8'}
    fig, axs = plt.subplots(len(rows), 4, figsize=(10, 2.3 * len(rows)))
    axs = np.atleast_2d(axs)
    for r, t in enumerate(rows):
        e = sel[t]; s, pt = e['scene'], e['point']
        it = S.runs_items(pt)[s]; se = dict(np.load(it['sealed']))
        tt, pp = pins(pt)
        surv = [k for k, o in enumerate(int(x) for x in se['object_ids']) if tt.get((s, o), {}).get('split') == 'undecided']
        if not surv:
            surv = list(range(len(se['object_ids'])))
        fr = RR['frames'][s]
        axs[r, 0].imshow(sm.Cam(g.Seq(s), fr['camera'], fr['t_return']).rgb); axs[r, 0].set_title('real, camera A, t_return', fontsize=8)
        vs = video_seed(pt, s, pp.get('VIDEO', {})) if (os.path.exists(OO + '/T3/video_p%d.json' % pt)) else None
        if vs:
            axs[r, 1].imshow(np.array(Image.open(vs[2]))); axs[r, 1].set_title('video (VACE-1.3B), seed %d' % vs[1], fontsize=8); e['video_seed'] = vs[1]
        else:
            axs[r, 1].text(0.5, 0.5, 'video row not scored', ha='center', fontsize=7)
        for c, rowname in ((2, 'A0'), (3, 'EGB-L_s0' if t == 4 else 'STEPB2M')):
            f = it['A0'] if rowname == 'A0' else (it['STEPB2M'] if rowname == 'STEPB2M' else '%s/T2/egb/EGB-L_s0/p%d/%s.npz' % (OO, pt, it['item']))
            fc = np.load(f); P, Q, w = np.asarray(fc['position'], float), np.asarray(fc['quaternion'], float), np.asarray(fc['weight'], float)
            i, med, cnt = pick(P, Q, w, se, surv)
            topdown(axs[r, c], se, P, Q, i, '%s member %d (top-down, m)' % (rowname, i))
            e['%s_member' % rowname] = dict(member=int(i), survivors_moved=int(med), source=f)
        for c in (0, 1):
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        axs[r, 0].set_ylabel(names[t] + '\n' + s.split('/')[-1], fontsize=7)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OO + '/report/fig_failures.' + ext, dpi=130)
    json.dump(dict(rule='report/failure_cases_rule.md (21:54 ET + addendum 22:26 ET)', selected={str(k): v for k, v in sel.items()},
                   pending={str(k): v for k, v in info.items()}), open(OO + '/report/failure_cases.json', 'w'), indent=1)
    print(json.dumps({k: (v['scene'], v['loss'], v['n_candidates']) for k, v in sel.items()}), info)


if __name__ == '__main__':
    main()
