"""Card PR7c: copy of pr7b_sheets.py for a third blind labeller (only recording indices 2,10,...,122 and output folder probes/pr7c/sheets_valid2 changed).
Sample: recordings at indices 2, 10, ..., 122 of sorted(T3/readout_real.json "frames") (16 recordings); rows BASE and LORA_D
(LORA fold = the fold whose clips hold the recording) for ALL 16; look points +0 and +2; seed 0; every object the read-out
returns (k in read(...) output: this is the "scored" set, equal to the T3r2 per_sample key set for seed 0).
Changes from pr7_audit_sheets.py: no key output, no read-out call / fraction written or printed anywhere, T3r2 call files are
NOT loaded, point parameterised (reference stays the t_turn real frame, as reread2.py does for every point), output under
probes/pr7b, unfinished clips are noted rather than failing. Sheet layout identical.
Outputs (new files only):
  probes/pr7c/sheets_valid2/<row>_p<k>/<scene>_obj<id>.png
  probes/pr7c/sheets_valid2_index.csv   (sheet, row, point, scene, object: no calls)
    OMP_NUM_THREADS=2 python pr7c_sheets.py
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
OUT = Path(OO + '/probes/pr7c')
CH = 260  # crop panel height in pixels


def clip_dir(row, scene, point):
    s = scene.replace('/', '__')
    if row == 'BASE':
        return Path(OO + '/jobs/run_video/clips/p%d' % point) / s / 'seed0', None
    for f in range(5):
        d = Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d/p%d' % (f, f, point)) / s / 'seed0'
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
    pick = [scenes[i] for i in range(2, 123, 8)]
    idx, notes = [], []
    for s in pick:
        fr = rr['frames'][s]
        pins = sorted(int(k) for k in rr['pins'].get(s, {}))
        A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
        for point in (0, 2):
            for row in ('BASE', 'LORA_D'):
                d, fold = clip_dir('BASE' if row == 'BASE' else 'LORA', s, point)
                if d is None or not (d / 'FINISHED').exists():
                    notes.append('%s p%d %s: no finished seed0 clip' % (row, point, s)); continue
                od = OUT / 'sheets_valid2' / ('%s_p%d' % (row, point)); od.mkdir(parents=True, exist_ok=True)
                F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
                assert F.shape == A.rgb.shape, (F.shape, A.rgb.shape)
                out, _ = read(F, A, pins)
                H, W = F.shape[:2]
                for k in pins:
                    if k not in out:   # membership only; the call itself is never used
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
                    p = od / name
                    assert not p.exists(), p
                    S.save(p)
                    idx.append(dict(sheet='sheets_valid2/%s_p%d/%s' % (row, point, name), row=row, point=point, scene=s,
                                    object=k, fold=fold if fold is not None else ''))
    with open(OUT / 'sheets_valid2_index.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(idx[0])); w.writeheader(); [w.writerow(r) for r in idx]
    cnt = {}
    for r in idx:
        cnt['%s_p%d' % (r['row'], r['point'])] = cnt.get('%s_p%d' % (r['row'], r['point']), 0) + 1
    print('recordings', len(pick), 'sheets', len(idx), cnt)
    for n in notes:
        print(n)


if __name__ == '__main__':
    main()
