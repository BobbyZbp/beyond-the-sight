"""Read-out v2 (card F; design and diagnosis: oov2/methods/readout2.md). Drop-in replacement for the E3 read-out
results/render_test/e3_readout/readout_rule.py: same call read(F, A, pins) -> ({pin: {"stayed", "frac"}}, ball).

Variant R2-RET (default). Inputs exactly as v1: the frame F to read, camera A's reference frame A.rgb (t_turn, end of the
look) and its masks A.ids. Per pin k: region = t_turn mask eroded 2 px; hk = circular mean hue of its saturated (>= 0.25)
pixels at t_turn; skip rules as v1 (region < 15 px, or < 30 % saturated: not scored). M = region pixels that match hk in the
REFERENCE (saturation >= 0.25 and hue within 25 deg). retention = share of M that still matches in F.
stayed  <=>  retention >= 0.5.  (|M| < 15: v1's absolute test frac >= 0.5.)  "frac" in the output = retention.
On F == A.rgb retention is 1 for every pin: no identical-frame floor. Constants are v1's; nothing is fitted.
The ball read-out is v1's, unchanged.

Switch a reader from v1 to v2: replace `from readout_rule import read` by `from readout2 import read` with
/pscratch/sd/b/bobby/rfr_b/oov2/code on sys.path (rfr on PYTHONPATH as for v1).
"""
import sys

import numpy as np
from scipy.ndimage import binary_erosion

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
import readout_rule as _v1  # noqa: E402

hsv = _v1.hsv
VARIANT = 'R2-RET'


def _match(h, s, reg, hk):
    dh = np.abs((h[reg] - hk + 180) % 360 - 180)
    return (s[reg] >= 0.25) & (dh <= 25)


def read(F, A, pins, variant=VARIANT):
    assert variant in ('R2-RET', 'R2-RETRGB'), variant
    hF, sF, _ = hsv(F); hA, sA, _ = hsv(A.rgb); out = {}
    for k in pins:
        reg = binary_erosion(A.ids == k, iterations=2)
        if reg.sum() < 15: continue
        sat = sA[reg] >= 0.25
        if sat.mean() < 0.3: continue
        hk = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hA[reg][sat])))))
        mA = _match(hA, sA, reg, hk); mF = _match(hF, sF, reg, hk)
        if mA.sum() < 15:                       # too few reference-matching pixels: v1's absolute test
            frac = float(mF.mean())
        else:
            keep = mF & mA
            if variant == 'R2-RETRGB':
                keep &= np.abs(F[reg].astype(float) - A.rgb[reg].astype(float)).mean(-1) <= 40
            frac = float(keep.sum() / mA.sum())
        out[k] = {"stayed": frac >= 0.5, "frac": frac}
    _, ball = _v1.read(F, A, [])                  # v1 ball read-out, unchanged (no pins)
    return out, ball
