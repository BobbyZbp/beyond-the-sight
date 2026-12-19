"""Card PA4 part A: blind-audit sheets for the RV2 renderer (rows RV2 strength 0.3 and the scene-memory render T0 without
repair), fold-0 development recordings, look point +0, sample0_seed0. Adapted copy of pa2_sheets.py (named pa4A_sheets.py
because code/pa4_sheets.py already holds part B's copy): same sheet layout (reference t_turn crop | return crop with the
object outline | whole return frame small with the crop box) and the same scored-object membership test (reference frame
only). Changes: clip locations and output folders; neutral random ids; the sheets of both rows are mixed in one shuffled
order (numpy default_rng(4)) and packed 6 per view picture. No read-out call, truth or table is opened, written or printed.
Outputs (new files only), under probes/rv2_audit/partA/:
  sheets/<id>.png, views/view_NNN.png (6 sheets each, shuffled), frames/<clipid>.png, fviews/fview_NN.png (2 frames each),
  index_partA.csv (sheet id, row, scene, object), clip_index_partA.csv (clip id, row, scene)   [not consulted while labelling]
    OMP_NUM_THREADS=2 python pa4A_sheets.py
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
CLIPS = Path(OO + '/jobs/run_rv2/f0/clips_RV2_s03/p0')
OUT = Path(OO + '/probes/rv2_audit/partA')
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


def sheet(A, F, mask):
    H, W = F.shape[:2]
    ys, xs = np.nonzero(mask)
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy, w, h = (bx0 + bx1) / 2, (by0 + by1) / 2, (bx1 - bx0) * 1.6, (by1 - by0) * 1.6
    box = (max(int(cx - w / 2), 0), max(int(cy - h / 2), 0), min(int(np.ceil(cx + w / 2)), W), min(int(np.ceil(cy + h / 2)), H))
    pa, pb = panel(A.rgb, mask, box), panel(F, mask, box)
    full = Image.fromarray(F.copy()); ImageDraw.Draw(full).rectangle(list(box), outline=(255, 0, 255), width=3)
    full = full.resize((int(W * CH / H), CH), Image.BILINEAR)
    S = Image.new('RGB', (pa.width + pb.width + full.width + 30, CH + 10), 'white')
    S.paste(pa, (5, 5)); S.paste(pb, (pa.width + 15, 5)); S.paste(full, (pa.width + pb.width + 25, 5))
    return S


def main():
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    if OUT.exists():
        sys.exit('refusing to overwrite ' + str(OUT))
    fins = sorted(CLIPS.glob('*/sample0_seed0/FINISHED'))
    assert len(fins) == 23, len(fins)
    rng = np.random.default_rng(4)
    items, clips = [], []   # (row, scene, object, sheet image) ; (row, scene, frame)
    for fin in fins:
        d = fin.parent
        m = json.load(open(d / 'meta.json'))
        assert m['point'] == 0 and m['sample'] == 0 and m['seed'] == 0 and 'demo_state' not in m
        s = m['scene']; sd = s.replace('/', '__')
        t0p = Path(OO + '/sys/t0/GT/p0/s0/%s/%s/%05d.png' % (sd, m['camera'], m['t_return']))
        assert str(t0p) == m['t0_picture'], (t0p, m['t0_picture'])
        seq = g.Seq(s)
        A = sm.Cam(seq, m['camera'], m['t_turn'])
        pins = sorted(k for k in seq.object_ids if seq.types.get(k) != 'ball')
        frames = {'RV2_s03': np.array(Image.open(d / 'readout_frame.png'))[..., :3],
                  'T0_norepair': np.array(Image.open(t0p))[..., :3]}
        for row, F in frames.items():
            assert F.shape == A.rgb.shape, (F.shape, A.rgb.shape)
            clips.append((row, s, F))
            for k in pins:
                if scored(A, k):
                    items.append((row, s, k, sheet(A, F, A.ids == k)))
    n = {r: sum(i[0] == r for i in items) for r in ('RV2_s03', 'T0_norepair')}
    print('sheets', len(items), 'per row', sorted(n.values()))   # counts only, no row names next to ids
    ids = set()

    def nid(p):
        while True:
            x = p + ''.join('%x' % v for v in rng.integers(0, 16, 6))
            if x not in ids:
                ids.add(x); return x
    order = rng.permutation(len(items))
    for sub in ('sheets', 'views', 'frames', 'fviews'):
        (OUT / sub).mkdir(parents=True)
    idx = []
    for i in order:
        row, s, k, S = items[i]
        sid = nid('s'); S.save(OUT / 'sheets' / (sid + '.png'))
        idx.append(dict(sheet=sid, row=row, scene=s, object=k, image=S))
    for v in range(0, len(idx), 6):
        grp = idx[v:v + 6]
        Wd = max(r['image'].width for r in grp) + 10
        V = Image.new('RGB', (Wd, sum(r['image'].height + 22 for r in grp)), 'white'); dr = ImageDraw.Draw(V); y = 0
        for r in grp:
            dr.text((5, y + 4), 'sheet ' + r['sheet'], fill=(0, 0, 0)); V.paste(r['image'], (5, y + 20)); y += r['image'].height + 22
        V.save(OUT / 'views' / ('view_%03d.png' % (v // 6)))
    corder = rng.permutation(len(clips))
    cidx = []
    for i in corder:
        row, s, F = clips[i]
        cid = nid('c'); Image.fromarray(F).save(OUT / 'frames' / (cid + '.png'))
        cidx.append(dict(clip=cid, row=row, scene=s, F=F))
    for v in range(0, len(cidx), 2):
        grp = cidx[v:v + 2]
        V = Image.new('RGB', (len(grp) * 650, 502), 'white'); dr = ImageDraw.Draw(V)
        for j, r in enumerate(grp):
            dr.text((j * 650 + 5, 4), 'clip ' + r['clip'], fill=(0, 0, 0)); V.paste(Image.fromarray(r['F']), (j * 650 + 5, 20))
        V.save(OUT / 'fviews' / ('fview_%02d.png' % (v // 2)))
    with open(OUT / 'index_partA.csv', 'x', newline='') as fh:
        w = csv.writer(fh); w.writerow(['sheet', 'row', 'scene', 'object'])
        [w.writerow([r['sheet'], r['row'], r['scene'], r['object']]) for r in idx]
    with open(OUT / 'clip_index_partA.csv', 'x', newline='') as fh:
        w = csv.writer(fh); w.writerow(['clip', 'row', 'scene'])
        [w.writerow([r['clip'], r['row'], r['scene']]) for r in cidx]
    with open(OUT / 'order_partA.txt', 'x') as fh:   # neutral: ids only, in labelling order
        fh.write('\n'.join(r['sheet'] for r in idx) + '\n')
    with open(OUT / 'clip_order_partA.txt', 'x') as fh:
        fh.write('\n'.join(r['clip'] for r in cidx) + '\n')
    print('views', (len(idx) + 5) // 6, 'clips', len(cidx), 'fviews', (len(cidx) + 1) // 2)


if __name__ == '__main__':
    main()
