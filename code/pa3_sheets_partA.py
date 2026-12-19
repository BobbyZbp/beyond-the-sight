"""Card PA3 part A: blind-audit sheets for rows REAL, BASE, T0_SYS (23 fold-0 recordings, point 0, seed 0 / sample 0).
Copy of pa2_sheets.py; only clip locations and output folders changed, plus neutral random sheet names and a shuffled
viewing order (numpy default_rng(3)). Scene / camera / t_turn / t_return come from the 23 unit files
jobs/run_sys/cv750_f0/queue/main/done/02_CV750_SYS_p0_k0_*.json. T3/* and tables/*.csv are NOT opened.
Row frames (as s3_read4.py builds the paths):
  REAL   : Cam(seq, camera, t_return).rgb
  BASE   : jobs/run_video/clips/p0/<scene__>/seed0/readout_frame.png
  T0_SYS : sys/t0/SYS_A0/p0/s0/<scene__>/<camera>/<t_return:05d>.png
No read-out call, truth or state file is loaded. Prints counts only (never the mapping).
Outputs: probes/final_audit/sheets_partA/<id>.png, pages_partA/page_partA_<n>.png (6 sheets each, shuffled order),
  frames_partA/<clipid>.png + pages (pass 2), partA_index.csv, partA_order.txt, partA_clip_index.csv, partA_clip_order.txt
    OMP_NUM_THREADS=2 python pa3_sheets_partA.py
"""
import csv
import glob
import json
import secrets
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
sys.path.insert(1, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(2, B + '/deps/code/released-from-rest/src')
UNITS = OO + '/jobs/run_sys/cv750_f0/queue/main/done/02_CV750_SYS_p0_k0_scene_*.json'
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


def font(sz):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def pages(ids, folder, prefix, per=6):
    folder.mkdir(parents=True, exist_ok=True)
    F = font(28)
    for n in range(0, len(ids), per):
        ims = [Image.open(folder.parent / (prefix + '_src') / (i + '.png')) for i in ids[n:n + per]]
        W = max(im.width for im in ims) + 10
        P = Image.new('RGB', (W, sum(im.height + 40 for im in ims)), 'white')
        y = 0; d = ImageDraw.Draw(P)
        for i, im in zip(ids[n:n + per], ims):
            d.text((5, y + 4), '[%d] %s' % (ids.index(i) + 1, i), fill=(0, 0, 0), font=F)
            P.paste(im, (5, y + 36)); y += im.height + 40
        P.save(folder / ('page_%s_%03d.png' % (prefix, n // per + 1)))


def main():
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    units = []
    for f in sorted(glob.glob(UNITS)):
        u = json.load(open(f))
        units.append((u['scene'], str(u['camera']), int(u['t_turn']), int(u['t_return'])))
    assert len(units) == 23, len(units)
    sd = OUT / 'sheets_partA_src'; fd = OUT / 'frames_partA_src'
    sd.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    idx, cidx, missing, resized = [], [], [], 0
    used = set()

    def nid():
        while True:
            x = secrets.token_hex(3)
            if x not in used:
                used.add(x); return x
    for s, cam, tt, tr in units:
        seq = g.Seq(s)
        A = sm.Cam(seq, cam, tt)
        H, W = A.rgb.shape[:2]
        ss = s.replace('/', '__')
        frames = {'REAL': sm.Cam(seq, cam, tr).rgb[..., :3]}
        bd = Path(OO + '/jobs/run_video/clips/p0') / ss / 'seed0'
        if (bd / 'FINISHED').exists():
            frames['BASE'] = np.array(Image.open(bd / 'readout_frame.png'))[..., :3]
        else:
            missing.append('BASE')
        tp = Path(OO) / 'sys/t0/SYS_A0/p0/s0' / ss / cam / ('%05d.png' % tr)
        if tp.exists():
            frames['T0_SYS'] = np.array(Image.open(tp))[..., :3]
        else:
            missing.append('T0_SYS')
        pins = sorted(k for k in seq.object_ids if seq.types.get(k) != 'ball')
        pins = [k for k in pins if scored(A, k)]
        for row, F in frames.items():
            if F.shape != A.rgb.shape:
                F = np.array(Image.fromarray(F).resize((W, H), Image.BILINEAR)); resized += 1
            cid = nid()
            cidx.append(dict(clip=cid, row=row, scene=s))
            S = Image.new('RGB', (2 * W + 10, H), 'white'); S.paste(Image.fromarray(A.rgb), (0, 0)); S.paste(Image.fromarray(F), (W + 10, 0))
            S.save(fd / (cid + '.png'))
            for k in pins:
                mask = A.ids == k
                ys, xs = np.nonzero(mask)
                bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                cx, cy, w, h = (bx0 + bx1) / 2, (by0 + by1) / 2, (bx1 - bx0) * 1.6, (by1 - by0) * 1.6
                box = (max(int(cx - w / 2), 0), max(int(cy - h / 2), 0), min(int(np.ceil(cx + w / 2)), W), min(int(np.ceil(cy + h / 2)), H))
                pa, pb = panel(A.rgb, mask, box), panel(F, mask, box)
                full = Image.fromarray(F.copy()); ImageDraw.Draw(full).rectangle(list(box), outline=(255, 0, 255), width=3)
                full = full.resize((int(W * CH / H), CH), Image.BILINEAR)
                Sh = Image.new('RGB', (pa.width + pb.width + full.width + 30, CH + 10), 'white')
                Sh.paste(pa, (5, 5)); Sh.paste(pb, (pa.width + 15, 5)); Sh.paste(full, (pa.width + pb.width + 25, 5))
                i = nid()
                Sh.save(sd / (i + '.png'))
                idx.append(dict(sheet=i, row=row, scene=s, object=k))
    with open(OUT / 'partA_index.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(idx[0])); w.writeheader(); [w.writerow(r) for r in idx]
    with open(OUT / 'partA_clip_index.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cidx[0])); w.writeheader(); [w.writerow(r) for r in cidx]
    rng = np.random.default_rng(3)
    order = [idx[j]['sheet'] for j in rng.permutation(len(idx))]
    corder = [cidx[j]['clip'] for j in rng.permutation(len(cidx))]
    open(OUT / 'partA_order.txt', 'x').write('\n'.join(order) + '\n')
    open(OUT / 'partA_clip_order.txt', 'x').write('\n'.join(corder) + '\n')
    pages(order, OUT / 'pages_partA', 'sheets_partA', 6)
    pages(corder, OUT / 'pages_partA_frames', 'frames_partA', 2)
    print('recordings', len(units), 'sheets', len(idx), 'clips', len(cidx), 'missing', len(missing), 'resized', resized,
          'per-row sheets', {r: sum(x['row'] == r for x in idx) for r in ('REAL', 'BASE', 'T0_SYS')})


if __name__ == '__main__':
    main()
