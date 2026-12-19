"""fig3_cube (card FIG3-COVCUBE, Dec 18; STORY_1218.md ADDENDUM 5, F6). New file; fig2v2_cube.py stays untouched.

Same data as fig2v2_cube.py: its data() and crop_box() are imported and called unchanged (all its checks run; cube2_lib's
tripwire keeps the sealed cube list closed). Development data only.
  recording: first recording of the sorted cube/split_dev.txt usable at the long look (cube2_lib.recordings(2))
  frames: camera A, look first frame, look last frame, real return (development raw frames)
  numbers: cube/port2/score.json['2'] rows CUBE-METHOD (S1_dprime_undecided, S1_ci, cov4, cov4_ci) and FROZEN (cov4,
           cov4_ci); n_usable
(a) three equal photos; (b) two interval plots under one header. Writes report2/common/fig3_cube.pdf (3.25 x 1.95 in),
.png (300 dpi), .json (every drawn number with its source).
"""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
sys.path.insert(0, OO + '/code')
import fig2v2_cube as OLD  # noqa: E402  (data loaders; nothing is written on import)
import fig3_style as S  # noqa: E402
from fig3_clash import check  # noqa: E402

OUT = OO + '/report2/common/fig3_cube'
SCORE = OLD.P2 + '/score.json'


def main():
    S.apply()
    D = OLD.data()
    N = D['nums']
    W, H = S.W_SINGLE, 1.95
    fig = plt.figure(figsize=(W, H))
    I = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])     # noqa: E731  axes in inches
    texts, lines, markers = [], [], []

    # ---- (a) photos: same crop, same size, thin black border, label above
    GUT = 0.24                      # left gutter for the panel labels
    g = 0.05
    pw = (W - GUT - 2 * g) / 3
    ph = pw * 3 / 4
    y_ph = H - 0.155 - ph
    box = OLD.crop_box(D)
    names = [('look0', 'look, first frame'), ('look1', 'look, last frame'), ('ret', 'real return')]
    for i, (k, lab) in enumerate(names):
        a = I(GUT + i * (pw + g), y_ph, pw, ph)
        im = np.asarray(Image.open(D['raw'] % D['frames'][k]).convert('RGB').crop(box))
        a.imshow(im, interpolation='lanczos', aspect='auto')
        a.set_xlim(-0.5, im.shape[1] - 0.5)
        a.set_ylim(im.shape[0] - 0.5, -0.5)
        S.frame_border(a)
        t = a.text(0.5, 1.0 + 0.03 / ph, lab, transform=a.transAxes, ha='center', va='bottom', fontsize=S.FS_MIN)
        texts.append(('photo ' + lab, t))
    texts.append(('(a)', S.panel_label(fig, '(a)', 0.0, (y_ph + ph + 0.03) / H, va='bottom')))

    # ---- (b) header and two interval plots
    y_hd = y_ph - 0.20
    texts.append(('(b)', S.panel_label(fig, '(b)', 0.0, y_hd / H, va='bottom')))
    texts.append(('header', fig.text(GUT / W, y_hd / H, 'long look, %d development recordings, object states' % N['n'],
                                     fontsize=S.FS_MIN, va='bottom', ha='left')))
    AXY, AXH = 0.17, y_hd - 0.17 - 0.18     # axes bottom and height (in); 0.18 in above for the two subtitles
    ROWS = dict(ours=1.0, copy=0.0)
    YL = (-0.35, 1.9)

    def mini(x, w, xt, xlab, xl, title):
        a = I(x, AXY, w, AXH)
        a.set_ylim(*YL)
        a.set_xlim(*xl)
        a.set_xticks(xt)
        a.set_xticklabels(xlab)
        a.set_yticks([])
        a.spines['left'].set_visible(False)
        a.tick_params(pad=1.5)
        t = a.text(0.0, 1.0 + 0.04 / AXH, title, transform=a.transAxes, ha='left', va='bottom', fontsize=S.FS_MIN)
        texts.append(('title ' + title, t))
        texts.extend(('xtick %s %s' % (title[:5], tt.get_text()), tt) for tt in a.get_xticklabels())
        return a

    def interval(a, name, v, ci, col, mk, yy, where):
        ln = a.plot(ci, [yy, yy], color=col, lw=S.LW_CI, solid_capstyle='butt', zorder=3)[0]
        mm = a.plot(v, yy, ls='none', marker=mk, ms=S.MS, mfc=col, mec=col, zorder=4)[0]
        lines.append((name, ln))
        markers.append((name, mm))
        lab = '%s %.2f' % (name, v)
        if where == 'left':
            t = a.text(ci[0], yy, lab + '  ', color=col, fontsize=S.FS_MIN, ha='right', va='center')
        elif where == 'right':
            t = a.text(ci[1], yy, '  ' + lab, color=col, fontsize=S.FS_MIN, ha='left', va='center')
        else:
            t = a.text(ci[0], yy + 0.25, lab, color=col, fontsize=S.FS_MIN, ha='left', va='bottom')
        texts.append(('label ' + name + ' ' + where, t))

    # left: sensitivity among cubes not yet moving, chance at 0
    a1 = mini(0.05, 1.50, [0, 0.5, 1], ['0', '0.5', '1'], (-0.6, 1.05), 'd\u2032 (cubes not yet moving)')
    ch = a1.axvline(0, color='black', lw=0.7, ls=(0, (2, 2)), zorder=2)
    lines.append(('chance line', ch))
    texts.append(('chance', a1.text(-0.04, ROWS['copy'], 'chance', fontsize=S.FS_MIN, ha='right', va='center')))
    interval(a1, 'ours', N['dp'], N['dp_ci'], S.C_OURS, S.M_OURS, ROWS['ours'], 'above')

    # right: state coverage of 4 futures, ours and the last-frame copy
    a2 = mini(1.74, W - 1.74 - 0.03, [0, 0.25, 0.5], ['0', '0.25', '0.5'], (0, 0.62),
              'state coverage (%d futures)' % D['K4'])
    interval(a2, 'ours', N['cov'], N['cov_ci'], S.C_OURS, S.M_OURS, ROWS['ours'], 'above')
    interval(a2, 'last-frame copy', N['cov_fr'], N['cov_fr_ci'], S.C_COPY, S.M_COPY, ROWS['copy'], 'above')

    clash = check(fig, texts, lines, markers)
    for c in clash:
        print('CLASH', c)
    S.save(fig, OUT)
    plt.close(fig)
    src = '%s ["2"]' % SCORE
    side = dict(size_in=[W, H], scene=D['scene'], camera=D['cam'], frames=D['frames'],
                frames_source='converted json frames[t_turn], frames[t_turn+2], frames[-1]; t_turn from cube2_lib (tturn_dev.json)',
                n_futures=D['K4'],
                numbers=dict(
                    n_recordings=dict(value=N['n'], source=src + '["n_usable"]'),
                    dprime_undecided_ours=dict(value=N['dp'], ci=N['dp_ci'], source=src + '["CUBE-METHOD"]["S1_dprime_undecided"], ["S1_ci"]'),
                    chance_dprime=dict(value=0, source='definition of d\u2032 (zero at chance)'),
                    cov4_ours=dict(value=N['cov'], ci=N['cov_ci'], source=src + '["CUBE-METHOD"]["cov4"], ["cov4_ci"]'),
                    cov4_last_frame_copy=dict(value=N['cov_fr'], ci=N['cov_fr_ci'], source=src + '["FROZEN"]["cov4"], ["cov4_ci"]')),
                clashes=clash)
    json.dump(side, open(OUT + '.json', 'w'), indent=1)
    print(json.dumps(side['numbers']))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
