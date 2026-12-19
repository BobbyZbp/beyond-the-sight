"""fig3_method (card FIG3-METHOD, Dec 18; STORY_1218.md ADDENDUM 5, "F2 method"). New file; fig2 files stay untouched.

The method in four dark boxes, (a) Perceive, (b) Imagine, (c) Select, (d) Render, input at the left and output at the right;
under each box one short line and one small picture made from the teaser recording's own data (development, short look):
  (a) last look frame (raw camera frame at t_turn) with the dataset's pose estimates of the scored pins projected into it
      source: seen npz of devfix/fold<f>/index.json targets['0'][scene]['seen'], keys position[-1], K[cam], w2c[cam]
      (cam = index of the teaser camera in converted/<scene>.json cameras.cam_id; checked against the read-out's pin masks)
  (b) top view of the table: pins at the turn (open rings, same seen npz) and where the pins end in a weighted sample of the
      rollouts (dots): A0 forecast npz (index.json ... ['A0']), keys position (N, objects, 3), weight (N)
  (c) one bar per scored pin, the selector's probability g, the threshold tau, pins counted as moved (d = 1) in our colour:
      devfix/oo/sys/belief3/SYS/p0/<item>_K4.npz keys g, tau, d, objects (g and d asserted equal to the SYSM file that
      produced the rendered futures, devfix/fold<f>/belief/SYSM/p0/<item>_K4.npz)
  (d) our future 1 as rendered: devfix/fold<f>/t0/T0_SYSM/p0/s0/<item>/<cam>/<t_return>.png (same file as the teaser)
The recording is the one in report2/common/fig2_teaser_v2.json. Writes report2/common/fig3_method.{pdf,png,json}.
    PYTHONPATH= .../env/rfr/bin/python fig3_method.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig3_style as S  # noqa: E402
import fig2_photolib as L  # noqa: E402

OO = L.OO
TEASER = OO + '/report2/common/fig2_teaser_v2.json'
STEM = OO + '/report2/common/fig3_method'
N_SAMPLE = 200                      # rollouts drawn by weight for the top view (rng 0)


def data():
    tz = json.load(open(TEASER))
    short = tz['scene'].split('/')[-1]
    r = L.rec(short)
    assert r['cam'] == tz['camera'] and r['t_return'] == tz['t_return'] and r['fold'] == tz['fold']
    assert [os.path.realpath(f) for f in r['files']['ours']] == [os.path.realpath(f) for f in tz['files']['ours']]
    tg = L.jl('%s/fold%d/index.json' % (L.DF, r['fold']))['targets']['0'][r['scene']]
    seen = np.load(tg['seen'])
    a0 = np.load(tg['A0'])
    meta = L.jl('%s/bowling/train/%s.json' % (L.CONV, short))
    ci = meta['cameras']['cam_id'].index(r['cam'])
    sysf = '%s/oo/sys/belief3/SYS/p0/%s__L3_K4.npz' % (L.DF, r['item'])
    smf = '%s/fold%d/belief/SYSM/p0/%s__L3_K4.npz' % (L.DF, r['fold'], r['item'])
    zs, zm = np.load(sysf), np.load(smf)
    assert np.allclose(zs['g'], zm['g']) and (zs['d'] == zm['d']).all() and (zs['objects'] == zm['objects']).all()
    # SYSM future 1 = stored SYS sample 0 (code/sys_belief_m.py docstring), so tau is the SYS file's
    assert int(zs['member_index'][0]) == int(zm['member_index'][0])
    # number of futures: SYSM member list, and every rendered future file exists
    assert len(zm['member_index']) == len(r['files']['ours']) and all(os.path.exists(f) for f in r['files']['ours'])
    return dict(r=r, tz=tz, seen=seen, a0=a0, ci=ci, sel=zs, sysf=sysf, smf=smf, seenf=tg['seen'], a0f=tg['A0'])


def project(P, K, w2c):
    X = w2c[:3, :3] @ P.T + w2c[:3, 3:4]
    uv = K @ X
    return (uv[:2] / uv[2]).T


def main():
    S.apply()
    D = data()
    r, seen, a0, ci, sel = D['r'], D['seen'], D['a0'], D['ci'], D['sel']
    oid = [int(x) for x in seen['object_ids']]
    keys = r['keys']                                         # scored pins (read-out set)
    col = {o: oid.index(o) for o in keys}
    P_turn = seen['position'][-1]                            # pose estimates at the last look frame (the turn)
    K, w2c = seen['K'][ci], seen['w2c'][ci]
    uv = project(P_turn, K, w2c)
    # check the camera: projected pins fall on the read-out's pin masks at t_turn
    bx = L.pin_boxes(r)
    err = [np.hypot(uv[col[o], 0] - (b[0] + b[2]) / 2, uv[col[o], 1] - (b[1] + b[3]) / 2) for o, b in bx.items()]
    print('projection vs pin masks, median px', round(float(np.median(err)), 2))
    assert np.median(err) < 8
    # future 1's member: its pins projected, so that the crop also holds where they land
    m1 = int(np.load(D['smf'])['member_index'][0])
    uv1 = project(a0['position'][m1], K, w2c)

    # ---------------- layout (inches) ----------------
    W, H = S.W_DOUBLE, 1.50
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    m = 0.012
    in_w, out_w, gap = 0.60, 0.94, 0.11
    cw = (W - 2 * m - in_w - out_w - 5 * gap) / 4              # column width = box width = picture width
    bh = 0.235
    yb_top = H - 0.046
    yb = yb_top - bh                                          # box bottom
    yc = yb + bh / 2
    y_line = yb - 0.045                                       # top of the line under each box
    line_h = 0.115
    ph_top = y_line - line_h - 0.04                           # top of the pictures
    ph = ph_top - 0.012                                       # picture height
    aspect = cw / ph
    xs = [m + in_w + gap + i * (cw + gap) for i in range(4)]

    def box(x, letter, name):
        ax.add_patch(FancyBboxPatch((x, yb), cw, bh, boxstyle='round,pad=0,rounding_size=0.035', fc=S.C_OURS, ec='black',
                                    lw=0.7))
        t1 = ax.text(0, yc, letter, color='white', ha='left', va='center', fontsize=S.FS_PANEL, fontweight='bold')
        t2 = ax.text(0, yc, ' ' + name, color='white', ha='left', va='center', fontsize=S.FS_PANEL)
        fig.canvas.draw()
        w1 = t1.get_window_extent().width / fig.dpi; w2 = t2.get_window_extent().width / fig.dpi
        x0 = x + (cw - w1 - w2) / 2
        t1.set_x(x0); t2.set_x(x0 + w1)
        return t1, t2

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.7, color='black', shrinkA=0, shrinkB=0))

    n_roll = int(a0['weight'].shape[0])
    K_fut = len(r['files']['ours'])
    lines = ["dataset's pose estimates",
             '{:,} physics rollouts'.format(n_roll),
             'probability a pin moved',
             'objects moved in memory']
    names = [('(a)', 'Perceive'), ('(b)', 'Imagine'), ('(c)', 'Select'), ('(d)', 'Render')]
    texts = []
    for i, x in enumerate(xs):
        box(x, *names[i])
        texts.append(ax.text(x + cw / 2, y_line, lines[i], ha='center', va='top', fontsize=S.FS_MIN))
        if i < 3:
            arrow((x + cw, yc), (xs[i + 1], yc))
    # input and output
    t_in = ax.text(m + in_w / 2, yc, '%d look\nframes' % len(r['look']), ha='center', va='center', fontsize=S.FS,
                   linespacing=1.1)
    arrow((m + in_w + 0.005, yc), (xs[0], yc))
    xo = xs[3] + cw + gap
    arrow((xs[3] + cw, yc), (xo, yc))
    t_out = ax.text(xo + 0.04, yc, '%d rendered futures\n(Fig. 1b)' % K_fut, ha='left', va='center', fontsize=S.FS,
                    linespacing=1.15)

    # input: the look frames as a small stack under the input label
    crop = crop_for(bx, uv1, col, keys, aspect)
    off = 0.05
    n = len(r['files']['look'])
    fw = in_w - (n - 1) * off
    fh = fw / aspect
    y0s = ph_top - ph / 2 - (fh + (n - 1) * off) / 2      # stack centred on the pictures
    for i, f in enumerate(r['files']['look']):
        d = (n - 1 - i) * off
        a = fig.add_axes([(m + (n - 1) * off - d) / W, (y0s + d) / H, fw / W, fh / H])
        a.imshow(L.load(f, crop), interpolation='lanczos', aspect='auto'); S.frame_border(a)

    # (a) last look frame, pose estimates marked
    def pax(i):
        a = fig.add_axes([xs[i] / W, (ph_top - ph) / H, cw / W, ph / H])
        return a
    a = pax(0)
    a.imshow(L.load(r['files']['look'][-1], crop), interpolation='lanczos', aspect='auto',
             extent=(crop[0], crop[2], crop[3], crop[1]))
    a.plot([uv[col[o], 0] for o in keys], [uv[col[o], 1] for o in keys], ls='none', marker='o', ms=3.2, mfc='white',
           mec='black', mew=0.5)
    a.set_xlim(crop[0], crop[2]); a.set_ylim(crop[3], crop[1]); S.frame_border(a)

    # (b) top view: pins at the turn and where they end in a weighted sample of the rollouts
    R = w2c[:3, :3]
    right, fwd = R[0].copy(), R[2].copy()
    up = -np.cross(right, fwd)                               # not used for plotting; table plane = world xy here
    right[2] = 0; fwd[2] = 0
    right /= np.linalg.norm(right); fwd /= np.linalg.norm(fwd)
    to2 = lambda P: np.stack([P[..., :3] @ right, P[..., :3] @ fwd], -1)
    w = a0['weight'] / a0['weight'].sum()
    idx = np.random.default_rng(0).choice(n_roll, size=N_SAMPLE, replace=True, p=w)
    pin_cols = [col[o] for o in keys]
    E2 = to2(a0['position'][idx][:, pin_cols])               # (N_SAMPLE, pins, 2)
    T2 = to2(P_turn[pin_cols])
    a = pax(1)
    a.plot(E2[..., 0].ravel(), E2[..., 1].ravel(), ls='none', marker='o', ms=1.6, mfc=S.C_OURS, mec='none', alpha=0.35)
    a.plot(T2[:, 0], T2[:, 1], ls='none', marker='o', ms=4.2, mfc='white', mec='black', mew=0.5, zorder=4)
    # camera: centre C = -R^T t; in this view "up" is the camera's forward direction, so the camera stands below the picture
    Cw = -w2c[:3, :3].T @ w2c[:3, 3]
    cam2 = to2(Cw)
    # limits: the pins at the turn and 98 % of the sampled end positions, equal scale, picture aspect
    pts = np.concatenate([T2, E2.reshape(-1, 2)])
    lo = np.minimum(np.percentile(pts, 1, 0), T2.min(0)); hi = np.maximum(np.percentile(pts, 99, 0), T2.max(0))
    cx, cy = (lo + hi) / 2; sx, sy = (hi - lo) * 1.18
    if sx / sy < aspect:
        sx = sy * aspect
    else:
        sy = sx / aspect
    a.set_xlim(cx - sx / 2, cx + sx / 2); a.set_ylim(cy - sy / 2, cy + sy / 2)
    S.frame_border(a)
    # label "top view" and, if a corner is free of data, a two-entry key (checked against every drawn point)
    fig.canvas.draw()
    disp = a.transData.transform(np.concatenate([E2.reshape(-1, 2), T2]))
    pad_px = 0.02 * fig.dpi

    def free(bbs):
        for bb in bbs:
            hit = ((disp[:, 0] > bb.x0 - pad_px) & (disp[:, 0] < bb.x1 + pad_px) & (disp[:, 1] > bb.y0 - pad_px)
                   & (disp[:, 1] < bb.y1 + pad_px))
            if hit.any():
                return False
        return True
    corners = [(0.03, 0.97, 'left', 'top'), (0.97, 0.97, 'right', 'top'), (0.03, 0.03, 'left', 'bottom'),
               (0.97, 0.03, 'right', 'bottom')]
    tv = None
    for cxx, cyy, ha_, va_ in corners:
        t = a.text(cxx, cyy, 'top view', transform=a.transAxes, ha=ha_, va=va_, fontsize=S.FS_MIN, color='black')
        fig.canvas.draw()
        if free([t.get_window_extent()]):
            tv = (cxx, cyy, ha_, va_); break
        t.remove()
    assert tv is not None, 'no free corner for "top view"'
    key_drawn = False
    for cxx, cyy, ha_, va_ in corners:
        if (cxx, cyy) == tv[:2]:
            continue
        # two rows: marker at a fixed offset, text after it; the block is anchored at the corner
        dy = 0.13 if va_ == 'bottom' else -0.13
        y_rows = [cyy + (dy if va_ == 'bottom' else 0), cyy + (0 if va_ == 'bottom' else dy)]
        arts = []
        for (txt, kw), yy in zip(((('pin at the turn', dict(ms=4.2, mfc='none', mec='black', mew=0.5))),
                                  (("pin's end in a rollout", dict(ms=1.6, mfc=S.C_OURS, mec='none', alpha=0.35)))), y_rows):
            if ha_ == 'left':
                mk = a.plot([cxx + 0.03], [yy], ls='none', marker='o', transform=a.transAxes, clip_on=False, **kw)[0]
                tt = a.text(cxx + 0.07, yy, txt, transform=a.transAxes, ha='left', va='center', fontsize=S.FS_MIN)
            else:
                tt = a.text(cxx, yy, txt, transform=a.transAxes, ha='right', va='center', fontsize=S.FS_MIN)
                fig.canvas.draw()
                x_txt0 = a.transAxes.inverted().transform(tt.get_window_extent().p0)[0]
                mk = a.plot([x_txt0 - 0.04], [yy], ls='none', marker='o', transform=a.transAxes, clip_on=False, **kw)[0]
            arts += [mk, tt]
        fig.canvas.draw()
        bbs = [x.get_window_extent() for x in arts]
        if free(bbs):
            key_drawn = (cxx, cyy, ha_, va_); break
        for x in arts:
            x.remove()
    print('top view label at', tv, '; key at', key_drawn)
    # camera side: the camera centre lies below the view (vertical axis = camera forward); note at the bottom edge
    y_lo = cy - sy / 2
    assert cam2[1] < y_lo, 'camera is not below the top view'
    xa = float(np.clip((cam2[0] - (cx - sx / 2)) / sx, 0.2, 0.8))
    cam_note = None
    for xa_try in [xa] + [v for v in (0.5, 0.75, 0.25, 0.85, 0.15) if v != xa]:
        an = a.annotate('camera', xy=(xa_try, 0.0), xytext=(xa_try, 0.16), xycoords='axes fraction', textcoords='axes fraction',
                        ha='center', va='bottom', fontsize=S.FS_MIN, color='black',
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=5, lw=0.5, color='black', shrinkA=0.5, shrinkB=0))
        fig.canvas.draw()
        bb = an.get_window_extent()
        p0 = a.transAxes.transform((xa_try - 0.01, 0.0)); p1 = a.transAxes.transform((xa_try + 0.01, 0.16))
        from matplotlib.transforms import Bbox
        if free([bb, Bbox([p0, p1])]):
            cam_note = xa_try; break
        an.remove()
    if cam_note is None:
        # no corner is fully free: take the place under the camera with the fewest covered rollout dots, none of them a ring;
        # the note gets a white backing so it stays legible (covered dots are reported)
        best = None
        for xa_try in np.linspace(0.15, 0.85, 15):
            an = a.annotate('camera', xy=(xa_try, 0.0), xytext=(xa_try, 0.13), xycoords='axes fraction',
                            textcoords='axes fraction', ha='center', va='bottom', fontsize=S.FS_MIN, color='black')
            fig.canvas.draw()
            bb = an.get_window_extent()
            hit = ((disp[:, 0] > bb.x0) & (disp[:, 0] < bb.x1) & (disp[:, 1] > a.transAxes.transform((0, 0))[1]) & (disp[:, 1] < bb.y1))
            an.remove()
            score = (bool(hit[-len(T2):].any()), int(hit.sum()), abs(xa_try - xa))
            if best is None or score < best[0]:
                best = (score, float(xa_try))
        assert not best[0][0], 'camera note would cover a ring'
        cam_note = best[1]
        a.annotate('camera', xy=(cam_note, 0.0), xytext=(cam_note, 0.13), xycoords='axes fraction', textcoords='axes fraction',
                   ha='center', va='bottom', fontsize=S.FS_MIN, color='black', zorder=5,
                   bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none'),
                   arrowprops=dict(arrowstyle='-|>', mutation_scale=5, lw=0.5, color='black', shrinkA=0.5, shrinkB=0))
        print('camera note covers %d of %d rollout dots' % (best[0][1], disp.shape[0] - len(T2)))
        cam_cover = best[0][1]
    else:
        cam_cover = 0
    print('camera note at x (axes fraction):', cam_note, '(camera u in axes fraction %.2f)' % ((cam2[0] - (cx - sx / 2)) / sx))
    inside =((E2[..., 0] > cx - sx / 2) & (E2[..., 0] < cx + sx / 2) & (E2[..., 1] > cy - sy / 2) & (E2[..., 1] < cy + sy / 2))
    print('share of sampled end positions inside the top view', round(float(inside.mean()), 3))

    # (c) selector probability per pin, left-to-right order of the pins in the last look frame
    so = [int(x) for x in sel['objects']]
    g = {o: float(v) for o, v in zip(so, sel['g'])}
    dd = {o: int(v) for o, v in zip(so, sel['d'])}
    tau = float(sel['tau'])
    order = sorted(keys, key=lambda o: uv[col[o], 0])
    a = fig.add_axes([(xs[2] + 0.09) / W, (ph_top - ph + 0.09) / H, (cw - 0.09) / W, (ph - 0.14) / H])  # tick labels inside the column
    xb = np.arange(len(order))
    # pin identity: a square under each bar in the pin's colour in the photo (median of the brighter half of the pixels of the
    # read-out's pin mask in the last look frame; the dataset's colour_key is a segmentation label, not the paint colour)
    ids = L.ids_mask(r['short'], r['cam'], r['t_turn'])
    im_last = L.load(r['files']['look'][-1])
    swatch = {}
    for o in order:
        px = im_last[ids == o].astype(float)
        lum = px @ np.array([0.299, 0.587, 0.114])
        swatch[o] = np.median(px[lum >= np.median(lum)], 0) / 255.0
    for xi, o in zip(xb, order):
        a.plot([xi], [-0.085], marker='s', ms=4.0, mfc=swatch[o], mec='black', mew=0.4, ls='none', clip_on=False,
               transform=a.get_xaxis_transform())
    a.bar(xb, [g[o] for o in order], width=0.62, color=[S.C_OURS if dd[o] else '#cfcfcf' for o in order], edgecolor='black',
          linewidth=0.4)
    a.axhline(tau, color='black', lw=0.6, ls=(0, (2.5, 1.5)))
    a.text(len(order) - 0.4, tau + 0.03, 'threshold', ha='right', va='bottom', fontsize=S.FS_MIN)
    a.set_ylim(0, 1); a.set_xlim(-0.6, len(order) - 0.4)
    a.set_yticks([0, 1]); a.set_yticklabels(['0', '1']); a.set_xticks([])
    a.tick_params(axis='y', length=2, pad=1.5, labelsize=S.FS_MIN)
    a.spines['bottom'].set_linewidth(S.LW_AXIS); a.spines['left'].set_linewidth(S.LW_AXIS)
    a.patch.set_alpha(0)

    # (d) our future 1, same crop as (a)
    a = pax(3)
    a.imshow(L.load(r['files']['ours'][0], crop), interpolation='lanczos', aspect='auto'); S.frame_border(a)

    # ---------------- checks ----------------
    fig.canvas.draw()
    ex = lambda t: t.get_window_extent()
    E_ = [(ex(t).x0 / fig.dpi, ex(t).x1 / fig.dpi) for t in texts]
    for i, (x0, x1) in enumerate(E_):
        print('line %d width %.3f in (column %.3f)' % (i, x1 - x0, cw))
        assert x1 - x0 <= cw, ('line wider than its box', lines[i])
    seps = [E_[i + 1][0] - E_[i][1] for i in range(3)]
    print('separation between lines (in):', [round(v, 3) for v in seps])
    assert min(seps) >= 0.06 and E_[0][0] >= m + in_w - 0.02, 'lines under the boxes run together'
    gap_d_out = ex(t_out).x0 / fig.dpi - E_[3][1]
    print('gap between the (d) line and the output label (in):', round(gap_d_out, 3))
    assert gap_d_out >= 0.06 or ex(t_out).y0 / fig.dpi > ex(texts[3]).y1 / fig.dpi + 0.03, '(d) line crowds the output label'
    e = ex(t_out); print('output text top', e.y1 / fig.dpi); assert e.x1 / fig.dpi <= W - 0.005 and e.y1 / fig.dpi <= H - 0.005, 'output text leaves the figure'
    e = ex(t_in); assert e.x1 / fig.dpi <= m + in_w + 0.005, 'input label too wide'

    meta = {'Creator': None, 'Producer': None, 'CreationDate': None}
    fig.savefig(STEM + '.pdf', metadata=meta)
    fig.savefig(STEM + '.png', dpi=S.DPI)
    plt.close(fig)

    J = dict(
        figure='fig3_method', script='code/fig3_method.py', printed_size_in=[W, H],
        recording=r['scene'], camera=r['cam'], camera_index_in_npz=ci, fold=r['fold'], look_frames=r['look'],
        t_turn=r['t_turn'], t_return=r['t_return'], teaser_json=TEASER,
        crop_xyxy=[int(c) for c in crop],
        input_frames={'files': r['files']['look'], 'source': 'fig2_photolib.rec(...)["files"]["look"]'},
        panel_a=dict(kind='data', frame=r['files']['look'][-1], marks='pose estimates of the scored pins at the last look frame',
                     source=D['seenf'], keys=['position[-1]', 'K[%d]' % ci, 'w2c[%d]' % ci], pins=keys,
                     uv_px={str(o): [round(float(uv[col[o], 0]), 1), round(float(uv[col[o], 1]), 1)] for o in keys},
                     check_median_px_to_readout_pin_masks=round(float(np.median(err)), 2)),
        panel_b=dict(kind='data', source=D['a0f'], keys=['position', 'weight'], n_rollouts=n_roll, n_sample=N_SAMPLE,
                     sample_rule='numpy default_rng(0).choice(N, %d, replace=True, p=weight)' % N_SAMPLE,
                     rings='pins at the turn, ' + D['seenf'] + ' position[-1]',
                     axes='table plane (world x, y), horizontal = camera right, vertical = camera forward, equal scale',
                     share_of_sampled_points_inside=round(float(inside.mean()), 3)),
        panel_c=dict(kind='data', source=D['sysf'], keys=['g', 'tau', 'd', 'objects'], checked_equal_to=D['smf'],
                     order='left to right in the last look frame (projected u)', pins_in_order=order,
                     g={str(o): round(g[o], 4) for o in order}, tau=tau, counted_moved=[o for o in order if dd[o]]),
        panel_d=dict(kind='data', file=r['files']['ours'][0], what='our future 1 at the return (post-fix render)',
                     member_index=m1, member_source=D['smf']),
        text=dict(lines=lines, n_rollouts=n_roll, n_futures=K_fut, n_look=len(r['look']), output_label=t_out.get_text(),
                  input_label=t_in.get_text(), panel_b_label='top view', panel_b_label_corner=list(tv[:2]),
                  panel_b_key=(["pin at the turn", "pin's end in a rollout"] if key_drawn else None),
                  panel_b_key_corner=(list(key_drawn[:2]) if key_drawn else None),
                  panel_b_rings='white inside, black edge = pins at the turn', panel_b_dots='faint, our colour = pin ends in rollouts',
                  panel_b_camera_note=dict(text='camera', x_axes_fraction=round(cam_note, 3),
                                           camera_u_axes_fraction=round(float((cam2[0] - (cx - sx / 2)) / sx), 3),
                                           source='camera centre -R^T t from w2c[%d]; below the view = camera side' % ci,
                                           rollout_dots_covered=cam_cover),
                  panel_c_swatches={str(o): [round(float(c), 3) for c in swatch[o]] for o in order},
                  panel_c_swatch_rule='median RGB of the brighter half of the pin mask pixels (fig2_photolib.ids_mask, t_turn) '
                                      'in the last look frame'),
    )
    json.dump(J, open(STEM + '.json', 'w'), indent=1)
    print('wrote', STEM + '.pdf/.png/.json')


def crop_for(bx, uv1, col, keys, aspect):
    """crop holding every scored pin at the turn (read-out masks) and future 1's pins, with the picture's aspect"""
    b = np.array(list(bx.values()), float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    p = np.array([uv1[col[o]] for o in keys])
    x0, y0 = min(x0, p[:, 0].min() - 30), min(y0, p[:, 1].min() - 30)
    x1, y1 = max(x1, p[:, 0].max() + 30), max(y1, p[:, 1].max() + 30)
    w, h = (x1 - x0) * 1.12, (y1 - y0) * 1.12
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, 640), min(h, 480)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(round(min(max(cx - w / 2, 0), 640 - w))); Y0 = int(round(min(max(cy - h / 2, 0), 480 - h)))
    return X0, Y0, X0 + int(round(w)), Y0 + int(round(h))


if __name__ == '__main__':
    main()
