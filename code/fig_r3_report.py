#!/usr/bin/env python
"""Card W5, result R3: paired return frames with the blind-audit bars. Restyled Dec 18 (card FIG-R3 restyle): shared style
(fig3_style), plain labels, same data. The previous version is fig_r3_report.py.before_restyle.

Top: return frames at the short look from the demo kit (rule of code/fig_teaser_report.py: the first two of the kit's
"several futures" recordings, captions_v1.json; real | base video model | our method, rendered before the data-loading fix).
Bottom: blind audit joined with truth (decision C49, verifier V20, tables/blind_audit_shares.csv, point +0): per row, the share
of truly moved pins the labeller saw displaced or lying, the share seen gone or altered, and the share of truly resting pins
seen moved. Recording counts per row are read from the csv's n_recordings column.
Bar colour = the method's colour in every figure (fig3_style); fill = which share.
Usage: python fig_r3_report.py [OUTDIR] -> OUTDIR/fig_r3.pdf, .png (300 dpi), .json (every plotted value + source).
"""
import csv
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_teaser_report import KIT  # noqa: E402
import cv2  # noqa: E402
import fig3_style as S  # noqa: E402
from fig3_clash import check  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CSV = OO + '/tables/blind_audit_shares.csv'
# row key, plain label, colour (one colour per method, as in the main figures); '%d' takes the csv's recording count
ROWS = [('REAL', 'real frames', S.C_REAL),
        ('T0_SYS', 'ours, before the data-loading fix', S.C_OURS),
        ('BASE', 'base video model (VACE-1.3B)', S.C_VIDEO),
        ('P1', 'told the pins are hit (first prompt)', S.C_VIDEO),
        ('VACE14B', 'VACE-14B', S.C_VIDEO),
        ('COGVX5BI2V', 'CogVideoX-5B-I2V (%d recordings)', S.C_VIDEO)]
# the kit's re-encoded column clips are 688 x 384 with the photo in rows 74-361 (burned-in header and notes cut away)
COLS = (('col1_real', 'real', 'camera returns'),
        ('col3_basevideo', 'base video model', 'first seed, last frame'),
        ('col5_ours', 'ours, before the', 'data-loading fix'))
PHOTO_TOP, PHOTO_BOTTOM = 74, 362
MEAS = [(('moved', 'MOVED'), 'truly moved, seen displaced or lying', 'solid'),
        (('moved', 'GONE_ALTERED'), 'truly moved, seen gone or altered', 'light'),
        (('stayed', 'MOVED'), 'truly resting, seen moved', 'open')]


def last_frame(path):
    cap, last = cv2.VideoCapture(path), None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        last = f
    assert last is not None and last.shape[:2] == (688, 384), path
    return cv2.cvtColor(last[PHOTO_TOP:PHOTO_BOTTOM], cv2.COLOR_BGR2RGB)


def shares():
    out, nrec = {}, {}
    for r in csv.DictReader(l for l in open(CSV) if not l.startswith('#')):
        if r['point'] == '+0':
            out[(r['row'], r['truth'], r['label'])] = float(r['share'])
            if r['label'] in ('MOVED', 'GONE_ALTERED'):        # the plotted labels only (other labels have own counts)
                nrec.setdefault(r['row'], set()).add(int(r['n_recordings']))
    for k, v in nrec.items():
        assert len(v) == 1, (k, v)
    return out, {k: v.pop() for k, v in nrec.items()}


def style(kind, col):
    if kind == 'solid':
        return dict(facecolor=col, edgecolor=col)
    if kind == 'light':
        return dict(facecolor=to_rgba(col, 0.35), edgecolor=col)
    return dict(facecolor='white', edgecolor=col)


def main(outdir):
    S.apply()
    s, nrec = shares()
    cap = json.load(open(os.path.join(KIT, 'captions_v1.json')))
    recs = cap['hero_candidates']['recordings'][:2]
    W, H = S.W_DOUBLE, 3.30
    fig = plt.figure(figsize=(W, H))
    I = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
    texts, side = [], dict(size_in=[W, H], recordings=recs, photos=[], bars=[],
                           sources=dict(photos=KIT + '/<recording>/p0/<clip>.mp4, last frame, rows 74-361',
                                        recordings=KIT + "/captions_v1.json ['hero_candidates']['recordings'][:2]",
                                        bars=CSV + ' point=+0, columns share and n_recordings'))
    # ---- photos (a)-(f): six equal frames, thin black border, two-line label above
    g_in, g_mid = 0.04, 0.16
    pw = (W - 4 * g_in - g_mid) / 6
    ph = pw * (PHOTO_BOTTOM - PHOTO_TOP) / 384
    y_ph = H - 0.30 - ph
    k = 0
    pairs = []
    for j, rec in enumerate(recs):
        for col, l1, l2 in COLS:
            x = k * pw + (k - (1 if k >= 3 else 0)) * g_in + (g_mid if k >= 3 else 0)
            ax = I(x, y_ph, pw, ph)
            im = last_frame(os.path.join(KIT, rec, 'p0', col + '.mp4'))
            ax.imshow(im, interpolation='lanczos', aspect='auto')
            S.frame_border(ax)
            letter = 'abcdef'[k]
            # panel letter bold, label plain, on the first line; second line plain
            t2 = ax.text(0.5, 1.0 + 0.045 / ph, l2, transform=ax.transAxes, ha='center', va='baseline', fontsize=S.FS_MIN)
            t1 = ax.text(0.5, 1.0 + 0.185 / ph, ' ' + l1, transform=ax.transAxes, ha='left', va='baseline', fontsize=S.FS_MIN)
            tl = S.panel_label(ax, '(%s)' % letter, 0.5, 1.0 + 0.185 / ph, va='baseline', ha='left')
            pairs.append((ax, tl, t1))
            texts += [('photo %s l1' % letter, t1), ('photo %s l2' % letter, t2), ('(%s)' % letter, tl)]
            side['photos'].append(dict(panel=letter, recording=rec, clip=col, label=[l1, l2], shape=list(im.shape),
                                       sha256=hashlib.sha256(im.tobytes()).hexdigest()))
            k += 1
    # centre each first line (bold panel letter + plain label) over its photo
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    for ax_, tl_, t1_ in pairs:
        aw = ax_.get_window_extent(rnd).width
        wl, wt = tl_.get_window_extent(rnd).width, t1_.get_window_extent(rnd).width
        x0 = 0.5 - (wl + wt) / 2 / aw
        tl_.set_x(x0)
        t1_.set_x(x0 + wl / aw)
    # ---- (g) blind audit bars
    AX_L, AX_R, AX_B = 1.98, 4.55, 0.40
    AX_T = y_ph - 0.42
    ax = I(AX_L, AX_B, AX_R - AX_L, AX_T - AX_B)
    h = 0.26
    labels = []
    for i, (row, lab, col) in enumerate(ROWS):
        lab = lab % nrec[row] if '%d' in lab else lab
        labels.append(lab)
        for m, (key, mname, kind) in enumerate(MEAS):
            v = s[(row, key[0], key[1])]
            ax.barh(i + (m - 1) * h, v, height=h, lw=0.5, **style(kind, col))
            side['bars'].append(dict(row=row, label=lab, truth=key[0], read=key[1], measure=mname, share=v,
                                     n_recordings=nrec[row]))
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels(labels)
    ax.tick_params(axis='y', length=0, pad=4)
    ax.invert_yaxis()
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
    ax.grid(True, axis='x', zorder=0)
    ax.set_axisbelow(True)
    xl = ax.set_xlabel('share of pins', labelpad=2)
    others = sorted(set(nrec.values()))
    n_main = nrec['REAL']
    assert all(nrec[r] == n_main for r, _, _ in ROWS if r != 'COGVX5BI2V')
    # rows whose recording count differs from the main count are named in the title with their count (read from the csv)
    exc = ['%s: %d' % (lab.split(' (')[0], nrec[r]) for r, lab, _ in ROWS if nrec[r] != n_main]
    ttl = 'blind audit at the short look: two AI labellers, %d recordings per row%s; ours before the data-loading fix' % (
        n_main, (' (%s)' % ', '.join(exc)) if exc else '')
    ty = (AX_T + 0.06) / H
    texts.append(('(g)', S.panel_label(fig, '(g)', 0.0, ty, va='bottom')))
    texts.append(('title g', fig.text(0.27 / W, ty, ttl, fontsize=S.FS, ha='left', va='bottom')))
    grey = S.C_NOTE
    handles = [plt.Rectangle((0, 0), 1, 1, lw=0.5, **style(kind, grey)) for _, _, kind in MEAS]
    lg = ax.legend(handles, [m[1] for m in MEAS], loc='upper left', bbox_to_anchor=((4.70 - AX_L) / (AX_R - AX_L), 1.0),
                   fontsize=S.FS_MIN, handlelength=1.4, handleheight=0.9, labelspacing=0.5, borderaxespad=0.0,
                   title='bar colour = method (as in all figures)\nfill = which share', title_fontsize=S.FS_MIN,
                   alignment='left')
    texts += [('key title', lg.get_title())] + [('key ' + t.get_text(), t) for t in lg.get_texts()]
    texts += [('ytick ' + t.get_text(), t) for t in ax.get_yticklabels()] + \
             [('xtick ' + t.get_text(), t) for t in ax.get_xticklabels()] + [('xlabel', xl)]
    # a bold panel letter and the plain words after it form one label; that pair may touch, nothing else may
    clash = [c for c in check(fig, texts)
             if not any(c == "text 'photo %s l1' touches text '(%s)'" % (q, q) for q in 'abcdef')]
    for c in clash:
        print('CLASH', c)
    side['clashes'] = clash
    side['nrec_values'] = others
    os.makedirs(outdir, exist_ok=True)
    meta = {'Creator': None, 'Producer': None, 'CreationDate': None}
    fig.savefig(os.path.join(outdir, 'fig_r3.pdf'), metadata=meta)
    fig.savefig(os.path.join(outdir, 'fig_r3.png'), dpi=S.DPI)
    plt.close(fig)
    json.dump(side, open(os.path.join(outdir, 'fig_r3.json'), 'w'), indent=1)
    print('wrote', os.path.join(outdir, 'fig_r3'))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else OO + '/report2/common')
