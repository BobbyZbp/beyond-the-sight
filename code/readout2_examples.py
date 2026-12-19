"""Card F step 1: 6 example crops of v1 read-out cases on REAL frames (sys/readout2/features.json picks them, deterministic:
first pin in sorted order of each kind). Each PNG: [t_turn crop | t_return crop | t_turn crop with region pixels that match
the pin hue (green) / do not (red)], scaled x3. Writes sys/readout2/examples/<kind>__<scene>_<obj>.png (no overwrite).
    PYTHONPATH=.../released-from-rest/src python readout2_examples.py
"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
from readout_rule import hsv  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
OUT = OO + '/sys/readout2/examples'


def kinds(rows):
    fl = lambda r: r['frac_A'] < 0.5
    return {
        'floor_FA': [r for r in rows if fl(r) and r['truth'] == 0],
        'floor_hit': [r for r in rows if fl(r) and r['truth'] == 1],
        'miss_left_region': [r for r in rows if not r['v1_moved_R'] and r['truth'] == 1 and r['own_R'] < 0.2 and r['other_R'] <= 0.2],
        'miss_occluded': [r for r in rows if not r['v1_moved_R'] and r['truth'] == 1 and r['other_R'] > 0.2],
        'nonfloor_FA': [r for r in rows if not fl(r) and r['v1_moved_R'] and r['truth'] == 0],
        'correct_stayed': [r for r in rows if not fl(r) and not r['v1_moved_R'] and r['truth'] == 0],
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = json.load(open(OO + '/sys/readout2/features.json'))['rows']
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    for kind, lst in kinds(rows).items():
        r = lst[0]; s, k = r['scene'], r['obj']; fr = rr[s]; seq = g.Seq(s)
        A = sm.Cam(seq, fr['camera'], fr['t_turn']); R = sm.Cam(seq, fr['camera'], fr['t_return'])
        reg = binary_erosion(A.ids == k, iterations=2)
        h, sat, _ = hsv(A.rgb)
        ok = sat[reg] >= 0.25
        hk = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(h[reg][ok])))))
        dh = np.abs((h - hk + 180) % 360 - 180)
        mt = reg & (sat >= 0.25) & (dh <= 25)
        x0, y0, x1, y1 = r['bbox']; p = 25
        ys = slice(max(y0 - p, 0), y1 + p); xs = slice(max(x0 - p, 0), x1 + p)
        ov = A.rgb.copy(); ov[mt] = [0, 255, 0]; ov[reg & ~mt] = [255, 0, 0]
        im = np.concatenate([A.rgb[ys, xs], np.full((A.rgb[ys, xs].shape[0], 3, 3), 255, np.uint8), R.rgb[ys, xs],
                             np.full((A.rgb[ys, xs].shape[0], 3, 3), 255, np.uint8), ov[ys, xs]], 1)
        im = Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), Image.NEAREST)
        f = OUT + '/%s__%s_%d.png' % (kind, s.split('/')[-1], k)
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + f)
        im.save(f)
        print(kind, len(lst), f, 'truth', r['truth'], 'frac_A %.2f frac_R %.2f own_R %.2f other_R %.2f bg_R %.2f hk %.0f' % (
            r['frac_A'], r['frac_R'], r['own_R'], r['other_R'], r['bg_R'], hk))


main()
