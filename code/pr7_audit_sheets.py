"""Card PR7 step 1: neutral audit sheets for a blind check of read-out v2 on GENERATED return frames (seed 0, look point +0).
Sample (card rule): recordings at indices 0, 8, ..., 120 of sorted(T3/readout_real.json "frames"); every object the read-out
v2 scores in them. Rows: BASE (jobs/run_video/clips/p0/<scene>/seed0) for all 16; LORA_D (jobs/run_lora/fK/clips_LORA_fK/p0/<scene>/seed0,
fold K = the fold that holds the recording) for the first 8.
Sheet = [reference crop (t_turn real frame) | generated return crop (readout_frame.png, the frame the read-out reads)] at the same
scale, crop = bounding box of the object's t_turn region grown by 60 % (each side by 30 %), region outline drawn thin (magenta) on
both, plus the whole return frame small with the crop box marked. No read-out call, truth or statistic on the picture.
Outputs (new files only):
  probes/pr7/sheets/<row>/<scene>_obj<id>.png
  probes/pr7/pages/page_###.png     (4 sheets stacked, each captioned only with its sheet file name: viewing aid)
  probes/pr7/sheets_index.csv       (sheet, row, scene, object: no calls)
  probes/pr7/key.csv                (read-out v2 call for seed 0 from T3r2 per_sample, plus a recomputation check) -- SEALED until labels saved
    python pr7_audit_sheets.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
sys.path.insert(1, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(2, B + '/deps/code/released-from-rest/src')
OUT = Path(OO + '/probes/pr7')
CH = 260  # crop panel height in pixels


def clip_dir(row, scene):
    s = scene.replace('/', '__')
    if row == 'BASE':
        return Path(OO + '/jobs/run_video/clips/p0') / s / 'seed0', None
    for f in range(5):
        d = Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d/p0' % (f, f)) / s / 'seed0'
        if (d / 'FINISHED').exists():
            return d, f
    return None, None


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
    from readout2 import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    scenes = sorted(rr['frames'])
    pick = [scenes[i] for i in range(0, 121, 8)]
    calls = {'BASE': json.load(open(OO + '/T3r2/video_s012_p0.json'))['per_sample']}
    lora = {}
    for f in range(5):
        lora[f] = json.load(open(OO + '/T3r2/lora_full_f%d_p0.json' % f))['per_sample']
    for r in ('BASE', 'LORA_D'):
        (OUT / 'sheets' / r).mkdir(parents=True, exist_ok=True)
    (OUT / 'pages').mkdir(parents=True, exist_ok=True)
    idx, key, sheets, notes = [], [], [], []
    for i, s in enumerate(pick):
        fr = rr['frames'][s]
        pins = sorted(int(k) for k in rr['pins'].get(s, {}))
        A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
        for row in ('BASE', 'LORA_D') if i < 8 else ('BASE',):
            d, fold = clip_dir('BASE' if row == 'BASE' else 'LORA', s)
            if d is None or not (d / 'FINISHED').exists():
                notes.append('%s %s: no finished seed0 clip' % (row, s)); continue
            ps = calls['BASE'] if row == 'BASE' else lora[fold]
            F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
            assert F.shape == A.rgb.shape, (F.shape, A.rgb.shape)
            out, _ = read(F, A, pins)
            H, W = F.shape[:2]
            for k in pins:
                kk = '%s|%d' % (s, k)
                if k not in out or kk not in ps:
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
                name = '%s_obj%d.png' % (s.replace('/', '__'), k)
                p = OUT / 'sheets' / row / name
                assert not p.exists(), p
                S.save(p)
                rel = 'sheets/%s/%s' % (row, name)
                sheets.append((rel, S))
                idx.append(dict(sheet=rel, row=row, scene=s, object=k))
                key.append(dict(sheet=rel, row=row, scene=s, object=k, fold=fold if fold is not None else '',
                                call_moved=ps[kk][0], frac=round(out[k]['frac'], 4),
                                recomputed_moved=int(not out[k]['stayed'])))
    for j in range(0, len(sheets), 4):
        grp = sheets[j:j + 4]
        Wp = max(S.width for _, S in grp)
        P = Image.new('RGB', (Wp, sum(S.height + 22 for _, S in grp)), 'white'); dp = ImageDraw.Draw(P); y = 0
        for rel, S in grp:
            dp.text((5, y + 5), rel, fill='black'); P.paste(S, (0, y + 20)); y += S.height + 22
        P.save(OUT / 'pages' / ('page_%03d.png' % (j // 4)))
    for fn, rows in (('sheets_index.csv', idx), ('key.csv', key)):
        with open(OUT / fn, 'x', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    mism = sum(r['call_moved'] != r['recomputed_moved'] for r in key)
    print('recordings', len(pick), 'sheets', {r: sum(x['row'] == r for x in idx) for r in ('BASE', 'LORA_D')},
          'pages', (len(sheets) + 3) // 4, 'key-vs-recompute mismatches', mism)
    for n in notes:
        print(n)


if __name__ == '__main__':
    main()
