"""Read-out v4 (card RO4; rules decision.md C26, C26a, C26b, C32): three classes per object, STAYED / MOVED / GONE_ALTERED,
scored on the binary split STAYED vs NOT-STAYED (C26b). Started from a copy of code/readout3.py (v3); inputs, object set,
skip rules, output classes and the numbers fields of v3 (s0, s_best, disp, new, tab, ...) are kept, so code/reread3.py-style
tools and code/score_video3.py's logic work unchanged with this module switched in (code/reread4.py, code/score_video4.py).
No ground truth, no physics, nothing trained on outcomes; the constants in THRESH are a small hand-made rule chosen on the
development sheets by a cross-validated choice BY RECORDING among a handful of candidate rules (code/readout4_dev.py; every
variant tried is in logs/method_variants.jsonl, method READOUT4; report reports_w/RO4_report.md).

Steps 1-4 are v3's (registration by phase correlation, table model, informative pixels I, template search over +-1.5 widths x
+-0.5 heights giving s0, s*, d*). What v4 adds (features computed from the same match map m[pixel, offset]):
 a. Displacement measured anisotropically and below one pixel: the peak of s(d) is refined by a parabola along x and along y
    (dxs, dys), and dn = hypot(dxs / width, dys / height). v3's disp = |d*| / width counted a vertical jitter of 4 px as a
    quarter-width shift and could not see shifts between whole pixels; the label rule is "about a quarter of its width".
 b. Upper part (head, top 40 % of the mask height) and lower part (bottom 40 %) matched separately: s0_top, sb_top, dxw_top
    (refined |dx| / width of the head's best match), and the same for the lower part. A leaning or displaced pin moves its
    head; a pin whose body is hidden by an arm keeps its head at its place.
 c. occ0 = share of I that at the place is neither object- nor table-coloured (something else in front, or recoloured).
 Class (binary decision first; v3's clauses with dn in place of disp, plus two clauses on the head):
    NOT-STAYED if s0_top < HTOP and tab >= HTAB          (head missing at its place and the place shows table: toppled,
                                                          shrunk; v3 read these STAYED because the body still matched)
    STAYED     elif (dn < DMIN and s* >= SST) or (s0 >= SST and s* - s0 < DGAIN)      (present at its place; v3 rule)
               or (dn < DMIN and s* >= SALT and tab <= TABMAX)                        (recoloured in place; v3 rule)
               or (s0_top >= SHEAD and occ0 >= OCC and tab <= TABMAX)  (head at its place, body hidden by an arm / hand)
    NOT-STAYED otherwise.  A NOT-STAYED object is MOVED if s* >= SMV and dn >= DMIN (present, displaced), else GONE_ALTERED.
    Constants: SST .5, SALT .4, TABMAX .15, SMV .6, DGAIN .15 (v3); DMIN .22 on dn (v3: .25 on disp), HTOP .3, HTAB .15,
    SHEAD .8, OCC .5 (new). With DISP='disp', DMIN .25 and HTOP < 0, SHEAD > 1 this is v3's rule exactly.
    read4(F, A, pins) -> ({pin: {"cls", "s0", "s_best", "disp", "dx", "dy", "tab", "new", "n_inf", ... v4 fields}},
                          {"shift": [dy, dx], "conf"})
"""
import sys

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from skimage.color import rgb2lab

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
import readout_rule as _v1  # noqa: E402

VERSION = 'v4'
CLASSES = ('STAYED', 'MOVED', 'GONE_ALTERED')
# feature constants (v3's) and the rule constants; the rule constants are set once (see module doc) and frozen
THRESH = dict(TO=20.0, TINF=12.0, REG=True, REGCONF=60.0,
              SST=0.5, SALT=0.4, TABMAX=0.15, SMV=0.6, DGAIN=0.15,             # v3's values, unchanged
              DISP='dn', DMIN=0.22, HTOP=0.3, HTAB=0.15, SHEAD=0.8, OCC=0.5,   # v4 (candidate c3, chosen by recording-wise CV)
              DTOP=9.0)                                                        # head-away clause off
MAXSHIFT = 40
TOPF = 0.4   # head = informative pixels in the top 40 % of the mask's height; lower part = bottom 40 %


def _lab(img):
    return rgb2lab(gaussian_filter(img.astype(np.float32) / 255.0, sigma=(1, 1, 0)))


def _hp(img):
    gr = img.astype(np.float32).mean(-1)
    return gr - gaussian_filter(gr, 4)


def register(F, A_rgb, ids):
    """integer (dy, dx) such that F[y + dy, x + dx] ~ A[y, x]; conf = peak / mean of the correlation surface (v3)."""
    ys, xs = np.nonzero(ids > 0)
    H, W = ids.shape
    if len(ys) == 0:
        return 0, 0, 0.0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = max(y1 - y0, 60), max(x1 - x0, 60)
    y0, y1, x0, x1 = max(y0 - my, 0), min(y1 + my, H), max(x0 - mx, 0), min(x1 + mx, W)
    a, f = _hp(A_rgb)[y0:y1, x0:x1], _hp(F)[y0:y1, x0:x1]
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    Fa, Ff = np.fft.fft2(a * win), np.fft.fft2(f * win)
    R = Ff * np.conj(Fa); R /= np.abs(R) + 1e-9
    c = np.real(np.fft.ifft2(R))
    c = np.fft.fftshift(c)
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    sub = c[max(cy - MAXSHIFT, 0):cy + MAXSHIFT + 1, max(cx - MAXSHIFT, 0):cx + MAXSHIFT + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    dy, dx = iy - min(cy, MAXSHIFT), ix - min(cx, MAXSHIFT)
    conf = float(sub.max() / (np.abs(c).mean() + 1e-12))
    return int(dy), int(dx), conf


def _shift(img, dy, dx):
    """G[y, x] = img[y + dy, x + dx] (edge-replicated)."""
    H, W = img.shape[:2]
    yy = np.clip(np.arange(H) + dy, 0, H - 1); xx = np.clip(np.arange(W) + dx, 0, W - 1)
    return img[yy][:, xx]


def _peak(s, oy, ox, Ry, Rx):
    """argmax of s (ties: smallest |d|) on the (2Ry+1) x (2Rx+1) offset grid, refined by a parabola along x and y."""
    r = np.hypot(oy, ox)
    best = s.max()
    cand = np.nonzero(s >= best - 1e-9)[0]
    j = cand[np.argmin(r[cand])]
    G = s.reshape(2 * Ry + 1, 2 * Rx + 1)
    iy, ix = oy[j] + Ry, ox[j] + Rx

    def para(a, b, c):
        den = a - 2 * b + c
        return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < -1e-9 else 0.0
    fx = para(G[iy, ix - 1], G[iy, ix], G[iy, ix + 1]) if 0 < ix < 2 * Rx else 0.0
    fy = para(G[iy - 1, ix], G[iy, ix], G[iy + 1, ix]) if 0 < iy < 2 * Ry else 0.0
    return j, float(best), ox[j] + fx, oy[j] + fy


def features(F, A, pins, T=THRESH):
    hA, sA, _ = _v1.hsv(A.rgb)
    H, W = A.ids.shape
    if T.get('REG', True):
        dy, dx, conf = register(F, A.rgb, A.ids)
        if conf < T.get('REGCONF', 0.0):
            dy, dx = 0, 0                                # weak peak (static camera, moving pins): no shift
    else:
        dy, dx, conf = 0, 0, 0.0
    Fr = _shift(F, dy, dx)
    LA, LF = _lab(A.rgb), _lab(Fr)
    anyobj = binary_dilation(A.ids > 0, iterations=3)
    out = {}
    for k in pins:
        mask = A.ids == k
        reg = binary_erosion(mask, iterations=2)
        if reg.sum() < 15:
            continue
        if (sA[reg] >= 0.25).mean() < 0.3:
            continue
        ys, xs = np.nonzero(mask)
        w = int(xs.max() - xs.min() + 1); h = int(ys.max() - ys.min() + 1)
        cy0, cy1, cx0, cx1 = max(ys.min() - 45, 0), min(ys.max() + 46, H), max(xs.min() - 45, 0), min(xs.max() + 46, W)
        mc, ac, lc = mask[cy0:cy1, cx0:cx1], anyobj[cy0:cy1, cx0:cx1], LA[cy0:cy1, cx0:cx1]
        ring = binary_dilation(mc, iterations=24) & ~binary_dilation(mc, iterations=12) & ~ac
        if ring.sum() < 30:
            ring = binary_dilation(mc, iterations=40) & ~ac
        tab = np.median(lc[ring], 0) if ring.sum() >= 10 else np.median(LA[A.ids == 0], 0)
        ry, rx = np.nonzero(reg)
        cA = LA[ry, rx]
        inf = np.linalg.norm(cA - tab, axis=1) >= T['TINF']
        if inf.sum() < 15:
            inf = np.ones(len(ry), bool)
        ry, rx, cA = ry[inf], rx[inf], cA[inf]
        Rx, Ry = int(np.ceil(1.5 * w)), int(np.ceil(0.5 * h))
        oy, ox = np.meshgrid(np.arange(-Ry, Ry + 1), np.arange(-Rx, Rx + 1), indexing='ij')
        oy, ox = oy.ravel(), ox.ravel()
        Y = np.clip(ry[:, None] + oy[None, :], 0, H - 1); X = np.clip(rx[:, None] + ox[None, :], 0, W - 1)
        cF = LF[Y, X]                                              # (n, m, 3)
        dO = np.linalg.norm(cF - cA[:, None, :], axis=2)
        dB = np.linalg.norm(cF - tab, axis=2)
        m = (dO < T['TO']) & (dO < dB)
        s = m.mean(0)
        r = np.hypot(oy, ox)
        near = r <= 1.5
        s0 = float(s[near].max())
        j, best, dxs, dys = _peak(s, oy, ox, Ry, Rx)
        z = (oy == 0) & (ox == 0); jz = int(np.nonzero(z)[0][0])
        tabsh = float(((dB[:, jz] < T['TO']) & (dB[:, jz] < dO[:, jz])).mean())
        # v4 c: neither object nor table at the place (best near-zero offset): occluder in front or recolour
        jn = int(np.nonzero(near)[0][np.argmax(s[near])])
        occ0 = float(((dO[:, jn] >= T['TO']) & (dB[:, jn] >= T['TO'])).mean())
        # v4 b: head (top) and lower part matched separately
        ytop, ybot = ys.min() + TOPF * h, ys.max() - TOPF * h
        part = {}
        for nm, sel in (('top', ry < ytop), ('bot', ry > ybot)):
            if sel.sum() >= 5:
                sp = m[sel].mean(0)
                jp, bp, dxp, dyp = _peak(sp, oy, ox, Ry, Rx)
                part[nm] = (float(sp[near].max()), bp, abs(dxp) / w, float(np.hypot(dxp / w, dyp / h)))
            else:
                part[nm] = (s0, float(best), abs(dxs) / w, float(np.hypot(dxs / w, dys / h)))
        # v3's "new" (reported, not used): new object-coloured pixels near the place
        pal = cA[np.linspace(0, len(cA) - 1, min(64, len(cA))).astype(int)]
        y0, y1 = max(ys.min() - h // 2, 0), min(ys.max() + h // 2 + 1, H)
        x0, x1 = max(xs.min() - h, 0), min(xs.max() + h + 1, W)

        def pinlike(L):
            P = L[y0:y1, x0:x1].reshape(-1, 1, 3)
            dp = np.linalg.norm(P - pal[None], axis=2).min(1)
            db = np.linalg.norm(P[:, 0] - tab, axis=1)
            return ((dp < T['TO']) & (dp < db)).reshape(y1 - y0, x1 - x0)
        pF, pA = pinlike(LF), pinlike(LA)
        others = (A.ids[y0:y1, x0:x1] > 0) & (A.ids[y0:y1, x0:x1] != k)
        new = pF & ~binary_dilation(pA, iterations=2) & ~binary_dilation(mask[y0:y1, x0:x1], iterations=2)
        newsh = float(new.sum() / len(ry))
        out[k] = dict(s0=round(s0, 4), s_best=round(best, 4), disp=round(float(r[j] / w), 4), dx=int(ox[j]), dy=int(oy[j]),
                      tab=round(tabsh, 4), new=round(newsh, 4), n_inf=int(len(ry)), w=w, h=h,
                      occl=round(float(others.mean()), 4),
                      dxs=round(dxs, 3), dys=round(dys, 3), dn=round(float(np.hypot(dxs / w, dys / h)), 4),
                      dxw=round(abs(dxs) / w, 4), occ0=round(occ0, 4),
                      s0_top=round(part['top'][0], 4), sb_top=round(part['top'][1], 4), dxw_top=round(part['top'][2], 4),
                      dn_top=round(part['top'][3], 4),
                      s0_bot=round(part['bot'][0], 4), sb_bot=round(part['bot'][1], 4), dxw_bot=round(part['bot'][2], 4),
                      dn_bot=round(part['bot'][3], 4))
    return out, dict(shift=[dy, dx], conf=round(conf, 3))


def binary(f, T=THRESH):
    """True = NOT-STAYED (see module doc). With DISP='disp' and DTOP = SHEAD = 9 this is v3's rule exactly."""
    s0, sb, d = f['s0'], f['s_best'], f[T.get('DISP', 'dn')]
    if f['dxw_top'] >= T.get('DTOP', 9.0) and f['sb_top'] >= T['SST'] and f['sb_top'] - f['s0_top'] >= T['DGAIN']:
        return True                                      # head found away from its place (tried as v4 c7; OFF: DTOP 9)
    if f['s0_top'] < T['HTOP'] and f['tab'] >= T['HTAB']:
        return True                                      # head missing at its place and the place shows table
    if (d < T['DMIN'] and sb >= T['SST']) or (s0 >= T['SST'] and sb - s0 < T['DGAIN']):
        return False                                     # present at its place
    if d < T['DMIN'] and sb >= T['SALT'] and f['tab'] <= T['TABMAX']:
        return False                                     # recoloured in place: still occupied (not table)
    if f['s0_top'] >= T['SHEAD'] and f['occ0'] >= T['OCC'] and f['tab'] <= T['TABMAX']:
        return False                                     # head at its place, body hidden by something in front
    return True


def classify(f, T=THRESH):
    if not binary(f, T):
        return 'STAYED'
    if f['s_best'] >= T['SMV'] and f[T.get('DISP', 'dn')] >= T['DMIN']:
        return 'MOVED'
    return 'GONE_ALTERED'


def read4(F, A, pins, T=THRESH):
    feats, reg = features(F, A, pins, T)
    for k, f in feats.items():
        f['cls'] = classify(f, T)
    return feats, reg


read3 = read4   # same signature as v3, so tools written for v3 can switch module
