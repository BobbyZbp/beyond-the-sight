"""fig2_cube: the second scene type (cube stacks), development part, long look, state level.

Card FIG-diagrams, 2026-12-18. New file. Rerunnable.  python fig2_cube.py [--out DIR] -> DIR/fig2_cube.pdf/.png (3.25 in wide)

What is read at run time (no number typed in):
- recording: the first recording of the sorted cube/split_dev.txt that is usable at the long look, by cube2_lib.recordings(2)
  (t_turn + 2 < t_return index; tturn_dev.json); asserted to be a key of the method's futures file
- frames: camera A = sorted(camera ids)[0] (PROTOCOL.md); look = t_turn .. t_turn + 2, return = last annotated frame, frame
  numbers from the converted json; unmasked development frames raw_extracted/dataset/cube_stacks/<scene>/<camera>/rgb/<frame>.jpg
- real poses: converted npz (turn pose = index t_turn, return pose = last index); moved = harness.outcome (2 cm or 45 deg)
- predicted poses: the method's first future, cube/port2/belief/TRANSFER/SYSM/p2/<item>_K4.npz position[0] (columns follow the
  converted object_ids); cubes seen moving during the look: futures_p2.json 'seen_moving'
- numbers: cube/port2/score.json['2'], row CUBE-METHOD (decision.md C68): S1_dprime_undecided + S1_ci, cov4 + cov4_ci;
  last-frame copy: row FROZEN cov4 + cov4_ci
- the matching future: the first of the 4 futures whose moved vector equals the truth on every scored cube, by the scorer's
  own rule (cube2_score.py: truth from cube/pins_p2.json, futures 'SYS-M|4'); asserted equal to the npz 'moved' rows
Card FIGFIX-diagrams: future 1 AND the matching future are drawn as two top views; cube numbers in the photos and the top
views; the four stacked cubes are one marker 'stack of N'; cut lengths go to fig2_cube.json for the caption.
Development data only. The sealed cube list is never opened (cube2_lib installs the tripwire).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from PIL import Image  # noqa: E402

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
import cube2_lib as C  # noqa: E402  (tripwire on import; outcome-blind recording list)

P2 = OO + '/cube/port2'
CONV = B + '/data/gs_physics/converted'
RAW = B + '/data/gs_physics/raw_extracted/dataset'
OUT = OO + '/report2/common'
POINT = 2                                   # the long look
NEAR = 20.0                                 # cm: predicted ends nearer than this stay inside the top view
OURS, GREY = '#483e8c', '#8c8c8c'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
FS = 7.5


def data():
    recs = sorted(C.recordings(POINT))
    scene = recs[0]
    fut = json.load(open('%s/belief/TRANSFER/futures_p%d.json' % (P2, POINT)))['recordings']
    assert scene in fut, scene
    f = fut[scene]
    meta = json.load(open('%s/%s.json' % (CONV, scene)))
    z = np.load('%s/%s.npz' % (CONV, scene))
    t = int(C.L.kept()[scene]['t_turn_index'])
    T = len(meta['frames']) - 1
    cams = meta['cameras']
    cam = sorted(cams['cam_id'])[0]
    ci = cams['cam_id'].index(cam)
    K, W = np.array(cams['K'][ci]), np.array(cams['w2c'][ci])
    ids = [int(i) for i in z['object_ids']]
    P, Q, V = z['position'], z['quaternion'], z['valid'].astype(bool)
    pr = np.load('%s/belief/TRANSFER/SYSM/p%d/%s_K4.npz' % (P2, POINT, f['item']))
    pins = json.load(open('%s/pins_p%d.json' % (C.CU, POINT)))
    truth = {int(r['object']): bool(r['outcome']) for r in pins if r['scene'] == scene}
    split = {int(r['object']): r['split'] for r in pins if r['scene'] == scene}
    objs = [o for o in f['objects'] if o in truth]
    F4 = np.array(f['futures']['SYS-M|4'], bool)[:, [f['objects'].index(o) for o in objs]]
    y = np.array([truth[o] for o in objs])
    match = [bool((F4[k] == y).all()) for k in range(len(F4))]
    assert any(match), 'no future matches the truth'
    km = match.index(True)
    und = np.array([split[o] == 'undecided' for o in objs])
    fa = {k: int((F4[k] & ~y & und).sum()) for k in range(len(F4))}    # false alarms among cubes not yet moving
    pmv = np.asarray(pr['moved'], bool)[:, [list(pr['objects']).index(o) for o in objs]]
    assert (pmv == F4).all(), 'npz moved rows differ from the futures file'
    cubes = []
    for j, i in enumerate(ids):
        o = meta['objects'][j]
        assert int(o['id']) == i
        if o['type'] in ('other', 'unknown'):
            continue
        mover = i == int(meta['mover_object'])
        if not mover and i not in f['objects']:
            continue
        ok = bool(V[t, j] and V[T, j])
        y = bool(C.H.outcome(P[t, j], Q[t, j], P[T, j], Q[T, j])[0]) if ok else None
        yh = [bool(C.H.outcome(P[t, j], Q[t, j], pr['position'][k, j], pr['quaternion'][k, j])[0])
              for k in range(pr['position'].shape[0])]
        if not mover:
            for k in range(len(yh)):
                assert yh[k] == bool(pr['moved'][k][list(pr['objects']).index(i)]), (i, k)
        if i in truth:
            assert truth[i] == y, (i, 'pins file and harness disagree')
        cubes.append(dict(id=i, col=j, mover=mover, seen=i in f['seen_moving'], valid=ok, moved=y, pred_moved=yh,
                          p0=P[t, j], p1=P[T, j], ph=[pr['position'][k, j] for k in range(pr['position'].shape[0])]))
    sc = json.load(open(P2 + '/score.json'))[str(POINT)]
    nums = dict(dp=sc['CUBE-METHOD']['S1_dprime_undecided'], dp_ci=sc['CUBE-METHOD']['S1_ci'],
                cov=sc['CUBE-METHOD']['cov4'], cov_ci=sc['CUBE-METHOD']['cov4_ci'],
                cov_fr=sc['FROZEN']['cov4'], cov_fr_ci=sc['FROZEN']['cov4_ci'], n=sc['n_usable'])
    frames = dict(look0=int(meta['frames'][t]), look1=int(meta['frames'][t + POINT]), ret=int(meta['frames'][T]))
    raw = '%s/%s/%s/rgb/%%05d.jpg' % (RAW, scene.replace('/train/', '/'), cam)
    return dict(scene=scene, cam=cam, K=K, W=W, cubes=cubes, nums=nums, frames=frames, raw=raw, K4=int(pr['position'].shape[0]),
                km=km, fa=fa, t=t, T=T)


def project(D, p):
    x = D['W'][:3, :3] @ p + D['W'][:3, 3]
    u = D['K'] @ x
    return u[:2] / u[2]


def crop_box(D):
    pts = np.array([project(D, c[k]) for c in D['cubes'] for k in ('p0', 'p1')])
    cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
    w = max(np.ptp(pts[:, 0]), 4 / 3 * np.ptp(pts[:, 1])) + 60          # 30 px margin each side, aspect 4:3
    h = w * 3 / 4
    return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)


def topview_axes(D):
    """horizontal axes aligned with camera A: X to the image right, Y away from the camera (vertical axis = world z, checked:
    the stacked cubes share x and y and differ in z)."""
    R = D['W'][:3, :3]
    fwd = R[2, :2] / np.linalg.norm(R[2, :2])                         # viewing direction, horizontal part
    r = np.array([fwd[1], -fwd[0]])                                    # exactly 90 degrees from it (orthonormal axes)
    if r @ R[0, :2] < 0:                                               # sign: towards the image right
        r = -r
    return lambda p: np.array([p[:2] @ r, p[:2] @ fwd]) * 100.0     # cm


def clip(a0, a1, lo, hi):
    """end point of the segment a0 -> a1 cut at the box [lo, hi] (a0 inside); returns (point, was_cut)."""
    d = a1 - a0
    t = 1.0
    for k in range(2):
        if d[k] > 0 and a1[k] > hi[k]:
            t = min(t, (hi[k] - a0[k]) / d[k])
        if d[k] < 0 and a1[k] < lo[k]:
            t = min(t, (lo[k] - a0[k]) / d[k])
    return a0 + t * d, t < 1.0


def arrow(ax, p, q, color, z):
    ax.add_patch(FancyArrowPatch(tuple(p), tuple(q), arrowstyle='-|>', mutation_scale=6, lw=0.8, color=color,
                                 shrinkA=0, shrinkB=0, zorder=z))


def stacks(D, tv, tol=2.0):
    """groups of non-pushed cubes whose horizontal start positions lie within tol cm of each other (a stack)."""
    cs = [c for c in D['cubes'] if not c['mover']]
    groups = []
    for c in cs:
        for g in groups:
            if np.linalg.norm(tv(g[0]['p0']) - tv(c['p0'])) < tol:
                g.append(c); break
        else:
            groups.append([c])
    return groups


def photo_numbers(a, D, box, key):
    """small cube numbers at each cube's projected centre (pose at the turn for the look frame, at the return otherwise)."""
    for c in D['cubes']:
        u = project(D, c[key]) - np.array(box[:2])
        a.text(u[0], u[1], str(c['id']), fontsize=FS, color='white', ha='center', va='center', zorder=6,
               path_effects=[pe.withStroke(linewidth=1.4, foreground='black')])


def draw(D, out):
    Wd = 3.25
    g = 0.05
    pw = (Wd - 2 * g) / 3
    ph = pw * 3 / 4
    yb, lx0, gap = 1.50, 0.36, 0.16                                   # bottom of the top views, left edge, gap (in)
    tw = (Wd - lx0 - gap - 0.08) / 2                                   # two top views side by side
    tv = topview_axes(D)
    ks = [0] if D['km'] == 0 else [0, D['km']]
    pts = [tv(c[k]) for c in D['cubes'] for k in ('p0', 'p1')]
    pts += [tv(c['ph'][k]) for c in D['cubes'] for k in ks if np.linalg.norm((c['ph'][k] - c['p0'])[:2]) * 100 <= NEAR]
    pts = np.array(pts)
    lo, hi = pts.min(0) - 3.0, pts.max(0) + 3.0
    lo, hi = np.floor(lo / 5) * 5, np.ceil(hi / 5) * 5                # round limits (multiples of 5 cm)
    th = tw * (hi[1] - lo[1]) / (hi[0] - lo[0])
    Hd = yb + th + 0.20 + ph + 0.15
    fig = plt.figure(figsize=(Wd, Hd))
    I = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])     # axes in inches
    # ---- row 1: photos (same crop for the three frames); cube numbers in the first look frame and the return
    box = crop_box(D)
    names = [('look0', 'look, first frame', None), ('look1', 'look, last frame', None), ('ret', 'return (real)', 'p1')]
    y0 = Hd - 0.15 - ph
    for i, (k, lab, key) in enumerate(names):
        a = I(i * (pw + g), y0, pw, ph)
        im = np.asarray(Image.open(D['raw'] % D['frames'][k]).convert('RGB').crop(box))
        a.imshow(im, interpolation='lanczos', aspect='auto'); a.set_xticks([]); a.set_yticks([])
        a.set_xlim(-0.5, im.shape[1] - 0.5); a.set_ylim(im.shape[0] - 0.5, -0.5)
        if key:
            photo_numbers(a, D, box, key)
        for sp in a.spines.values():
            sp.set_linewidth(0.6)
        a.set_title(lab, fontsize=FS, pad=2)
    # ---- row 2: two top views (future 1 and the first future that moves exactly the cubes that really move)
    groups = stacks(D, tv)
    dx = 0.045 * (hi[0] - lo[0])                                        # label offset beside a marker
    cut_len = {}
    axes = []
    for n, k in enumerate(ks):
        ax = I(lx0 + n * (tw + gap), yb, tw, th)
        axes.append(ax)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        inset = 0.015 * (hi - lo)
        cut_len[k] = []
        for c in D['cubes']:
            a0 = tv(c['p0'])
            if c['mover']:
                continue
            if c['valid'] and c['moved']:                              # arrows only where the outcome rule says moved
                arrow(ax, a0, tv(c['p1']), 'black', 4)
            if c['pred_moved'][k]:
                e, cut = clip(a0, tv(c['ph'][k]), lo + inset, hi - inset)
                arrow(ax, a0, e, OURS, 2)
                if cut:
                    cut_len[k].append(float(np.linalg.norm((c['ph'][k] - c['p0'])[:2]) * 100))   # world horizontal, cm
        for c in D['cubes']:                                           # markers on top, one per stack
            if c['mover']:
                a0 = tv(c['p0'])
                ax.plot(*a0, 's', ms=3.5, mfc=GREY, mec=GREY, zorder=6)
                ax.text(a0[0] + dx, a0[1], str(c['id']), fontsize=FS, ha='left', va='center', zorder=7)
        for grp in groups:
            c = grp[0]
            a0 = np.mean([tv(q['p0']) for q in grp], 0)
            ax.plot(*a0, '^' if c['seen'] else 'o', ms=3.5, mfc='white', mec='black', mew=0.7, zorder=5)
            if len(grp) == 1:
                ax.text(a0[0] - dx, a0[1], str(c['id']), fontsize=FS, ha='right', va='center', zorder=7)
            else:
                ax.text(a0[0] - 0.5 * dx, a0[1] + 0.035 * (hi[1] - lo[1]), 'stack of %d' % len(grp), fontsize=FS, ha='left',
                        va='bottom', zorder=7)
        ax.set_aspect('equal')
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
        ax.tick_params(labelsize=FS, pad=1.5)
        if n:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('cm, away from camera', fontsize=FS, labelpad=1)
        ax.grid(True, ls=(0, (2, 3)), lw=0.4, color='#cccccc')
        ttl = 'future %d' % (k + 1)
        mv = [str(c['id']) for c in D['cubes'] if not c['mover'] and c['pred_moved'][k]]
        ttl += (': only %s move' % ' and '.join([', '.join(mv[:-1]), mv[-1]] if len(mv) > 1 else mv)
                if k == D['km'] else ': %d false alarms' % D['fa'][k])
        ax.set_title(ttl, fontsize=FS, pad=2, loc='left')
    fig.text((lx0 + (len(ks) * tw + (len(ks) - 1) * gap) / 2) / Wd, (yb - 0.29) / Hd, 'cm, to the right (top view)',
             fontsize=FS, ha='center', va='bottom')
    # ---- legend in one band under the top views
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color='black', lw=0.8, label='real move'),
         Line2D([], [], color=OURS, lw=0.8, label='ours (cut at edge)'),
         Line2D([], [], ls='', marker='s', ms=3.5, mfc=GREY, mec=GREY, label='pushed cube'),
         Line2D([], [], ls='', marker='o', ms=3.5, mfc='white', mec='black', mew=0.7, label='not yet moving'),
         Line2D([], [], ls='', marker='^', ms=3.5, mfc='white', mec='black', mew=0.7, label='already moving')]
    la = I(0.0, yb - 0.64, Wd, 0.30); la.axis('off')
    la.legend(handles=h, loc='center', ncol=3, fontsize=FS, frameon=False, handlelength=1.4, handletextpad=0.4,
              columnspacing=0.9, labelspacing=0.3, borderaxespad=0)
    # ---- row 3: the two development numbers (all recordings, object states)
    N = D['nums']
    def mini(x, w, rows, xt, xl, title, chance=None):
        a = I(x, 0.15, w, 0.40)
        n = len(rows)
        for j, (lab, v, ci, col) in enumerate(rows):
            yy = n - 1 - j
            a.plot(ci, [yy, yy], color=col, lw=1.0, solid_capstyle='butt')
            a.plot(v, yy, 'o', ms=3.5, color=col)
            a.text(ci[0], yy + 0.2, '%s %.2f' % (lab, v), color=col, fontsize=FS, ha='left', va='bottom')
        if chance is not None:
            a.axvline(chance, color='black', lw=0.6, ls=(0, (2, 2)))
            a.text(chance, -0.75, 'chance ', fontsize=FS, ha='right', va='bottom')
        a.set_yticks([])
        a.set_ylim(-0.8, 1.75)
        a.set_xticks(xt); a.set_xticklabels([('%g' % x) for x in xt], fontsize=FS); a.set_xlim(*xl)
        a.tick_params(pad=1.5, length=2)
        for sp in ('top', 'right', 'left'):
            a.spines[sp].set_visible(False)
        a.tick_params(axis='y', length=0)
        a.set_title(title, fontsize=FS, pad=2, loc='left')
        return a
    mini(0.05, 1.45, [('ours', N['dp'], N['dp_ci'], OURS)], [0, 0.5, 1], (-0.45, 1.1),
         "d′, cubes not yet moving", chance=0)
    mini(1.80, 1.40, [('ours', N['cov'], N['cov_ci'], OURS), ('last-frame copy', N['cov_fr'], N['cov_fr_ci'], GREY)],
         [0, 0.25, 0.5], (0, 0.62), 'coverage of %d futures' % D['K4'])
    fig.text(0.05 / Wd, 0.72 / Hd, 'All %d development recordings (long look, object states):' % N['n'],
             fontsize=FS, ha='left', va='bottom')
    save(fig, out)
    side = dict(scene=D['scene'], camera=D['cam'], frames=D['frames'], futures_drawn=[k + 1 for k in ks],
                matching_future=D['km'] + 1, n_futures=D['K4'],
                false_alarms_not_yet_moving={str(k + 1): v for k, v in D['fa'].items()},
                stacks=[[c['id'] for c in g] for g in groups if len(g) > 1],
                cut_arrow_lengths_cm={str(k + 1): [round(v, 1) for v in sorted(cut_len[k])] for k in ks},
                numbers=D['nums'])
    json.dump(side, open(out + '.json', 'w'), indent=1)
    print(json.dumps(side))


def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=200)
    plt.close(fig)
    print('wrote', out + '.pdf')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    D = data()
    print(D['scene'], D['cam'], D['frames'], 'K', D['K4'])
    tv = topview_axes(D)
    for c in D['cubes']:
        print(c['id'], 'mover' if c['mover'] else '', 'seen' if c['seen'] else '', 'moved', c['moved'], 'pred', c['pred_moved'],
              'start', tv(c['p0']).round(1), 'real', tv(c['p1']).round(1), 'pred', [tv(q).round(1).tolist() for q in c['ph']])
    print(D['nums'])
    draw(D, os.path.join(a.out, 'fig2_cube'))


if __name__ == '__main__':
    main()
