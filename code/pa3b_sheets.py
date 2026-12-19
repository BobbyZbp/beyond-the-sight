"""Card PA3, PART B: blind-audit sheets for rows P1, VACE14B, COGVX5BI2V (look point +0, seed 0, the 23 fold-0 recordings).
Adapted copy of pa2_sheets.py. Same sheet layout (reference t_turn crop | generated return crop with the object outline |
whole return frame small with the crop box). Changes: clip locations and output folders only, plus neutral random sheet
names (row and object kept in an index file) and shuffled labelling order (numpy default_rng(3)).
Clip locations (path-building of s3_read4.py):
  P1         jobs/run_base2/clips_B2_P1/p0/<scene>/seed0/readout_frame.png
  VACE14B    jobs/run_b14/clips14b/p0/<scene>/seed0/readout_frame.png      (VACE-14B +0)
  COGVX5BI2V jobs/run_base3/COGVX5BI2V/clips/p0/<scene>/seed0/readout_frame.png
Recordings: the 23 scenes named by jobs/run_sys/cv750_f0/queue/main/done/02_CV750_SYS_p0_k0_*.json (scene, camera, t_turn).
T3/* is NOT opened. Scored set reproduced from the read-out's membership test (reference frame only). No call, truth, belief
or state is loaded, written or printed.
Outputs (new files only):
  probes/final_audit/sheets_partB/<id>.png           one per (row, recording, object)
  probes/final_audit/frames_partB/<id>.png           one per (row, recording): reference frame | return frame
  probes/final_audit/index_partB.csv                 sheet id -> row, scene, object   (not consulted while labelling)
  probes/final_audit/frames_index_partB.csv          frame id -> row, scene
  probes/final_audit/order_partB.txt                 sheet ids in labelling order (default_rng(3) permutation)
  probes/final_audit/frames_order_partB.txt          frame ids in labelling order
  probes/final_audit/views_partB/v<NNN>.png          up to 6 sheets stacked, in labelling order (what the labeller looks at)
    OMP_NUM_THREADS=2 python pa3b_sheets.py
"""
import csv
import json
import secrets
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
DONE = Path(OO + '/jobs/run_sys/cv750_f0/queue/main/done')
ROWS = {'P1': Path(OO + '/jobs/run_base2/clips_B2_P1/p0'),
        'VACE14B': Path(OO + '/jobs/run_b14/clips14b/p0'),
        'COGVX5BI2V': Path(OO + '/jobs/run_base3/COGVX5BI2V/clips/p0')}
OUT = Path(OO + '/probes/final_audit')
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
    assert not (OUT / 'index_partB.csv').exists(), 'already built'
    (OUT / 'sheets_partB').mkdir(parents=True, exist_ok=True); (OUT / 'frames_partB').mkdir(parents=True, exist_ok=True)
    units = [json.load(open(p)) for p in sorted(DONE.glob('02_CV750_SYS_p0_k0_*.json'))]
    assert len(units) == 23
    idx, fidx, notes, used = [], [], [], set()

    def newid(prefix):
        while True:
            x = prefix + secrets.token_hex(4)
            if x not in used:
                used.add(x); return x
    for u in units:
        s = u['scene']; sd = s.replace('/', '__')
        seq = g.Seq(s)
        A = sm.Cam(seq, u['camera'], u['t_turn'])
        pins = sorted(k for k in seq.object_ids if seq.types.get(k) != 'ball')
        H, W = A.rgb.shape[:2]
        for row, root in ROWS.items():
            d = root / sd / 'seed0'
            if not (d / 'FINISHED').exists():
                notes.append('%s %s: no finished seed0 clip' % (row, s)); continue
            m = json.load(open(d / 'meta.json'))
            assert m['point'] == 0 and m['seed'] == 0 and m['scene'] == s and str(m['camera']) == str(u['camera']) \
                and m['t_turn'] == u['t_turn'], (row, s)
            F = np.array(Image.open(d / 'readout_frame.png').convert('RGB'))
            if F.shape != A.rgb.shape:
                notes.append('%s %s: frame %s resized to %s' % (row, s, F.shape, A.rgb.shape))
                F = np.array(Image.fromarray(F).resize((W, H), Image.BICUBIC))
            for k in pins:
                if not scored(A, k):
                    continue
                sid = newid('s')
                idx.append(dict(sheet=sid, row=row, scene=s, object=k))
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
                S.save(OUT / 'sheets_partB' / (sid + '.png'))
            fid = newid('f')
            fidx.append(dict(frame=fid, row=row, scene=s))
            S = Image.new('RGB', (2 * W + 10, H), 'white'); S.paste(Image.fromarray(A.rgb), (0, 0)); S.paste(Image.fromarray(F), (W + 10, 0))
            S.save(OUT / 'frames_partB' / (fid + '.png'))
        print(s, len(idx), flush=True)
    with open(OUT / 'index_partB.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(idx[0])); w.writeheader(); [w.writerow(r) for r in idx]
    with open(OUT / 'frames_index_partB.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(fidx[0])); w.writeheader(); [w.writerow(r) for r in fidx]
    rng = np.random.default_rng(3)
    order = [idx[i]['sheet'] for i in rng.permutation(len(idx))]
    forder =[fidx[i]['frame'] for i in rng.permutation(len(fidx))]
    (OUT / 'order_partB.txt').write_text('\n'.join(order) + '\n')
    (OUT / 'frames_order_partB.txt').write_text('\n'.join(forder) + '\n')
    # viewing pictures: up to 6 sheets stacked with their id printed above each
    vd = OUT / 'views_partB'; vd.mkdir(exist_ok=True)
    for j in range(0, len(order), 6):
        ims = [Image.open(OUT / 'sheets_partB' / (x + '.png')) for x in order[j:j + 6]]
        Wv = max(i.width for i in ims); V = Image.new('RGB', (Wv, sum(i.height + 22 for i in ims)), 'white'); y = 0
        dr = ImageDraw.Draw(V)
        for x, im in zip(order[j:j + 6], ims):
            dr.text((5, y + 4), x, fill=(0, 0, 0)); V.paste(im, (0, y + 20)); y += im.height + 22
        V.save(vd / ('v%03d.png' % (j // 6)))
    print('sheets', len(idx), {r: sum(x['row'] == r for x in idx) for r in ROWS}, 'frames', len(fidx),
          {r: sum(x['row'] == r for x in fidx) for r in ROWS})
    for n in notes:
        print(n)


if __name__ == '__main__':
    main()
