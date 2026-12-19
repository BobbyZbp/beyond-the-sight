"""Read-out v3 (card RO3; rules decision.md C26, C26a): three classes per object, STAYED / MOVED / GONE_ALTERED.
Inputs exactly as read-out v2 (code/readout2.py): the frame F to read, camera A's reference frame A.rgb (t_turn) and its masks
A.ids; object set and skip rules are v2's (region = t_turn mask eroded 2 px, < 15 px or < 30 % saturated: not scored), so the
keys equal v2's. No ground truth, no physics, nothing trained on outcomes; the constants in THRESH were fixed once on the
development data (methods note in reports_w/RO3_report.md; every set tried is in logs/method_variants.jsonl, method READOUT3).

Method (all colours in CIE Lab after a Gaussian blur, sigma 1 px):
 1. Frame registration (C26a ii): integer translation of F against A by phase correlation of high-passed grey images in a
    window around the pin group (all pin masks' bounding box grown by its own size); |shift| <= 40 px. F is shifted back
    before anything else, so a whole-picture shift is not motion.
 2. Table model per object: median Lab of the reference's background (id 0, not within 3 px of any object) in a ring
    12-24 px around the object. Informative pixels I = region pixels whose reference colour is >= TINF from the table
    (an orange pin on wood keeps only its truly orange pixels: no hue camouflage).
 3. Template search: for offsets d in a window (+-1.5 widths, +-0.5 heights), s(d) = share of I whose colour in F at x+d is
    within TO of the reference colour at x AND closer to it than to the table. s0 = max s(d) over |d| <= 1 px;
    (d*, s*) = argmax (ties: smallest |d|); disp = |d*| / object width.
    A registration peak weaker than REGCONF (peak / mean) is ignored (shift 0): real cameras are static.
 4. tab = share of I that is table-coloured in F at the same place (gone evidence); new = pixels in a neighbourhood that
    carry the object's colours in F but not in A, per |I| (computed and reported; NOT used: NEW = 99, it fired on ghost
    blobs of generated frames, variant v3-a in the log). blob = largest connected blob of such pixels in a +-4-width window,
    per |I| (reported; NOT used: BLOB unset = 99; with BLOB .7 real MOVED share .68 but LORA_D GONE recall .52, v3-d).
 Class: STAYED   if disp < DMIN and s* >= SST, or (s0 >= SST and s* - s0 < DGAIN)         (present, same place, upright)
                 or disp < DMIN and s* >= SALT and tab <= TABMAX                            (recoloured in place, still there)
        MOVED    elif s* >= SMV and disp >= DMIN                                             (present, displaced)
        GONE_ALTERED otherwise                     (vanished, melted, recoloured beyond SALT, or left the search window)
 Note: on real frames and renders a pin that falls usually leaves the +-1.5-width window or lies outside the template's
 shape, so it is GONE_ALTERED there; C26a (i) counts that as a hit through the real frame's class.
    read3(F, A, pins) -> ({pin: {"cls", "s0", "s_best", "disp", "dx", "dy", "tab", "new", "n_inf"}}, {"shift": [dy, dx], "conf"})
"""
import sys

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label as _label
from skimage.color import rgb2lab

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
import readout_rule as _v1  # noqa: E402

VERSION = 'v3'
CLASSES = ('STAYED', 'MOVED', 'GONE_ALTERED')
# fixed once on development data (see module doc); a dict so that the development script can pass candidate sets
THRESH = dict(TO=20.0, TINF=12.0, SST=0.5, SALT=0.4, TABMAX=0.15, SMV=0.6, DMIN=0.25, DGAIN=0.15, NEW=99.0, REG=True, REGCONF=60.0)
MAXSHIFT = 40


def _lab(img):
    return rgb2lab(gaussian_filter(img.astype(np.float32) / 255.0, sigma=(1, 1, 0)))


def _hp(img):
    gr = img.astype(np.float32).mean(-1)
    return gr - gaussian_filter(gr, 4)


def register(F, A_rgb, ids):
    """integer (dy, dx) such that F[y + dy, x + dx] ~ A[y, x]; conf = peak / mean of the correlation surface."""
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
        # table ring, computed in a crop with a 45 px margin (identical to the full-frame dilation: iterations <= 40)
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
        s0 = float(s[r <= 1.5].max())
        best = s.max()
        cand = np.nonzero(s >= best - 1e-9)[0]
        j = cand[np.argmin(r[cand])]
        # gone evidence at the place: table-coloured in F
        z = (oy == 0) & (ox == 0); jz = int(np.nonzero(z)[0][0])
        tabsh = float(((dB[:, jz] < T['TO']) & (dB[:, jz] < dO[:, jz])).mean())
        # new object-coloured pixels nearby (toppled / displaced copy): palette = up to 64 informative reference colours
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
        # wider window (+-4 widths or +-1 height sideways, -0.5 .. +1 height vertically): largest connected blob of new
        # object-coloured pixels, per |I| ("present elsewhere": a displaced or lying copy of the object)
        wy0, wy1 = max(ys.min() - h // 2, 0), min(ys.max() + h + 1, H)
        wx0, wx1 = max(xs.min() - max(4 * w, h), 0), min(xs.max() + max(4 * w, h) + 1, W)
        y0, y1, x0, x1 = wy0, wy1, wx0, wx1
        pFw, pAw = pinlike(LF), pinlike(LA)
        neww = pFw & ~binary_dilation(pAw, iterations=2) & ~binary_dilation(mask[y0:y1, x0:x1], iterations=2)
        lab_, nlab = _label(neww)
        blob = float(np.bincount(lab_.ravel())[1:].max() / len(ry)) if nlab else 0.0
        out[k] = dict(s0=round(s0, 4), s_best=round(float(best), 4), disp=round(float(r[j] / w), 4), dx=int(ox[j]), dy=int(oy[j]),
                      tab=round(tabsh, 4), new=round(newsh, 4), blob=round(blob, 4), n_inf=int(len(ry)), w=w, h=h,
                      occl=round(float(others.mean()), 4))
    return out, dict(shift=[dy, dx], conf=round(conf, 3))


def classify(f, T=THRESH):
    s0, sb, dp = f['s0'], f['s_best'], f['disp']
    if (dp < T['DMIN'] and sb >= T['SST']) or (s0 >= T['SST'] and sb - s0 < T['DGAIN']):
        return 'STAYED'
    if dp < T['DMIN'] and sb >= T.get('SALT', 9) and f['tab'] <= T.get('TABMAX', -1):
        return 'STAYED'                                  # recoloured in place: still occupied (not table), partial match
    if (sb >= T['SMV'] and dp >= T['DMIN']) or f['new'] >= T['NEW'] or f.get('blob', 0.0) >= T.get('BLOB', 99.0):
        return 'MOVED'
    return 'GONE_ALTERED'


def read3(F, A, pins, T=THRESH):
    feats, reg = features(F, A, pins, T)
    for k, f in feats.items():
        f['cls'] = classify(f, T)
    return feats, reg
