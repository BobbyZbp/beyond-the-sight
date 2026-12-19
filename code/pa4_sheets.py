"""Card PA4 part B: blind-audit sheets for RV2 rows s01 and s02 (look point 0, sample0_seed0, 23 fold-0 recordings each).
Copy of pa2_sheets.py; only clip locations and output folders changed, plus neutral shuffled sheet ids (numpy default_rng(4)).
Same sheet layout (reference t_turn crop | generated return crop with object outline | whole return frame small with box).
No read-out call, no truth, no state picture is loaded, written or printed.
Outputs (new files only), all under probes/rv2_audit/partB/:
  sheets/<id>.png, views/v<nn>.png (6 sheets per view), index_partB.csv (id -> row, scene, object; not consulted while labelling)
  frames/<cid>.png, fviews/f<nn>.png (2x2 return frames), clip_index_partB.csv
    OMP_NUM_THREADS=2 python pa4_sheets.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
sys.path.insert(1, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(2, B + '/deps/code/released-from-rest/src')
RUN = Path(OO + '/jobs/run_rv2/f0')
ROWS = ('RV2_s01', 'RV2_s02')
OUT = Path(OO + '/probes/rv2_audit/partB')
CH = 260  # crop panel height in pixels


def hsv_s(rgb):
    x = rgb.astype(float) / 255; mx, mn = x.max(-1), x.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)


def scored(A, k):
    """membership test of readout_rule.read / readout2.read (reference only)."""
    reg = binary_erosion(A.ids == k, iterations=2)
    if reg.sum() < 15:
        return False
    return (hsv_s(A.rgb)[reg] >= 0.25).mean() >= 0.3


def outline(mask):
    m = mask
    e = m.copy()
    e[1:, :] &= m[:-1, :]; e[:-1, :] &= m[1:, :]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
    return m & ~e


def panel(img, mask, box):
    x0, y0, x1, y1 = box
    c = Image.fromarray(img[y0:y1, x0:x1])
    sc = CH / (y1 - y0)
    w = max(int(round((x1 - x0) * sc)), 1)
    c = c.resize((w, CH), Image.BICUBIC)
    m = np.array(Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((w, CH), Image.NEAREST)) > 127
    a = np.array(c); a[outline(m)] = (255, 0, 255)
    return Image.fromarray(a)


def main():
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rng = np.random.default_rng(4)
    items, clips = [], []   # (row, scene, k, sheet image) ; (row, scene, frame)
    for row in ROWS:
        n = 0
        for d in sorted((RUN / ('clips_' + row) / 'p0').glob('*/sample0_seed0')):
            assert (d / 'FINISHED').exists(), d
            m = json.load(open(d / 'meta.json'))
            assert m['point'] == 0 and m['sample'] == 0 and m['seed'] == 0
            s = m['scene']; n += 1
            seq = g.Seq(s)
            A = sm.Cam(seq, m['camera'], m['t_turn'])
            pins = sorted(k for k in seq.object_ids if seq.types.get(k) != 'ball')
            F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
            assert F.shape == A.rgb.shape, (F.shape, A.rgb.shape)
            H, W = F.shape[:2]
            clips.append((row, s, F))
            for k in pins:
                if not scored(A, k):
                    continue
                mask = A.ids == k
                ys, xs = np.nonzero(mask)
                bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                cx, cy, w, h = (bx0 + bx1) / 2, (by0 + by1) / 2, (bx1 - bx0) * 1.6, (by1 - by0) * 1.6
                box = (max(int(cx - w / 2), 0), max(int(cy - h / 2), 0), min(int(np.ceil(cx + w / 2)), W), min(int(np.ceil(cy + h / 2)), H))
                pa, pb = panel(A.rgb, mask, box), panel(F, mask, box)
                full = Image.fromarray(F.copy()); ImageDraw.Draw(full).rectangle(list(box), outline=(255, 0, 255), width=3)
                full = full.resize((int(W * CH / H), CH), Image.BILINEAR)
                S = Image.new('RGB', (pa.width + pb.width + full.width + 30, CH + 10), 'white')
                S.paste(pa, (5, 5)); S.paste(pb, (pa.width + 15, 5)); S.paste(full, (pa.width + pb.width + 25, 5))
                items.append((row, s, k, S))
        assert n == 23, (row, n)
    # neutral shuffled ids (labelling order = id order)
    perm = rng.permutation(len(items))
    (OUT / 'sheets').mkdir(parents=True, exist_ok=True); (OUT / 'views').mkdir(exist_ok=True)
    idx = []
    for pos, i in enumerate(perm):
        row, s, k, S = items[i]
        sid = 'S%03d' % pos
        S.save(OUT / 'sheets' / (sid + '.png'))
        idx.append(dict(sheet=sid, row=row, scene=s, object=k))
    with open(OUT / 'index_partB.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(idx[0])); w.writeheader(); [w.writerow(r) for r in idx]
    # views: 6 sheets stacked, each with its id written on a strip
    for v in range(0, len(perm), 6):
        group = [('S%03d' % p, items[perm[p]][3]) for p in range(v, min(v + 6, len(perm)))]
        Wv = max(S.width for _, S in group) + 70
        V = Image.new('RGB', (Wv, sum(S.height + 4 for _, S in group)), 'white'); dr = ImageDraw.Draw(V); y = 0
        for sid, S in group:
            dr.text((4, y + 120), sid, fill=(0, 0, 0)); V.paste(S, (66, y)); y += S.height + 4
        V.save(OUT / 'views' / ('v%02d.png' % (v // 6)))
    # second pass: whole return frames, neutral shuffled clip ids
    cperm = rng.permutation(len(clips))
    (OUT / 'frames').mkdir(exist_ok=True); (OUT / 'fviews').mkdir(exist_ok=True)
    cidx = []
    for pos, i in enumerate(cperm):
        row, s, F = clips[i]
        cid = 'C%02d' % pos
        Image.fromarray(F).save(OUT / 'frames' / (cid + '.png'))
        cidx.append(dict(clip=cid, row=row, scene=s))
    with open(OUT / 'clip_index_partB.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cidx[0])); w.writeheader(); [w.writerow(r) for r in cidx]
    for v in range(0, len(cperm), 4):
        V = Image.new('RGB', (2 * 832 + 10, 2 * 480 + 10), 'white'); dr = ImageDraw.Draw(V)
        for j, p in enumerate(range(v, min(v + 4, len(cperm)))):
            x, y = (j % 2) * 842, (j // 2) * 490
            V.paste(Image.fromarray(clips[cperm[p]][2]), (x, y)); dr.rectangle([x, y, x + 40, y + 14], fill=(255, 255, 255))
            dr.text((x + 3, y + 2), 'C%02d' % p, fill=(0, 0, 0))
        V.save(OUT / 'fviews' / ('f%02d.png' % (v // 4)))
    print('sheets', len(items), 'clips', len(clips))


if __name__ == '__main__':
    main()
