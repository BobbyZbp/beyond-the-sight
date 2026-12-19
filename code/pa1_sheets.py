"""Card PA1: blind-audit sheets for the 46 pilot clips (row PILOT500, look points 0 and 2, sample 0 seed 0).
Adapted copy of pr7c_sheets.py. Same sheet layout (reference t_turn crop | generated return crop with the object outline |
whole return frame small with the crop box).
Changes: clip location = jobs/run_sys/f0_pilot500/clips_PILOT500/p<k>/<scene>/sample0_seed0 (readout_frame.png = the model
frame nearest t_return, as sys_infer.py writes it); recording, camera A and t_turn come from the clip's own meta.json.
T3/* is NOT opened (blinding): the candidate objects are the recording's non-ball objects (as readout_rule.py's own harness
builds its pin list) and the scored set is reproduced from the read-out's membership test, which depends on the
reference frame only (eroded t_turn mask >= 15 px and >= 30 % saturated pixels). The read-out itself is never called;
no call, fraction, truth or state picture is loaded, written or printed.
Outputs (new files only):
  probes/pilot_audit/sheets_p500/p<k>/<scene>_obj<id>.png
  probes/pilot_audit/sheets_p500_index.csv   (sheet, point, scene, object; written once all 46 clips are finished)
    OMP_NUM_THREADS=2 python pa1_sheets.py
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
CLIPS = Path(OO + '/jobs/run_sys/f0_pilot500/clips_PILOT500')
OUT = Path(OO + '/probes/pilot_audit')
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
    idx, notes, nclips = [], [], 0
    for point in (0, 2):
        for d in sorted((CLIPS / ('p%d' % point)).glob('*/sample0_seed0')):
            if not (d / 'FINISHED').exists():
                notes.append('p%d %s: not finished' % (point, d.parent.name)); continue
            nclips += 1
            m = json.load(open(d / 'meta.json'))
            assert m['point'] == point and m['sample'] == 0 and m['seed'] == 0
            s = m['scene']
            seq = g.Seq(s)
            A = sm.Cam(seq, m['camera'], m['t_turn'])
            pins = sorted(k for k in seq.object_ids if seq.types.get(k) != 'ball')
            od = OUT / 'sheets_p500' / ('p%d' % point); od.mkdir(parents=True, exist_ok=True)
            F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
            assert F.shape == A.rgb.shape, (F.shape, A.rgb.shape)
            H, W = F.shape[:2]
            for k in pins:
                if not scored(A, k):
                    continue
                name = '%s_obj%d.png' % (s.split('/')[-1], k)
                p = od / name
                idx.append(dict(sheet=str(p), point=point, scene=s, object=k))
                if p.exists():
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
                S.save(p)
            # whole return frame per clip (for the second pass), reference frame beside it
            fp = OUT / 'frames_p500' / ('p%d' % point); fp.mkdir(parents=True, exist_ok=True)
            q = fp / ('%s.png' % s.split('/')[-1])
            if not q.exists():
                S = Image.new('RGB', (2 * W + 10, H), 'white'); S.paste(Image.fromarray(A.rgb), (0, 0)); S.paste(Image.fromarray(F), (W + 10, 0))
                S.save(q)
    print('clips', nclips, 'sheets', len(idx), {p: sum(r['point'] == p for r in idx) for p in (0, 2)})
    for n in notes:
        print(n)
    if nclips == 46 and not (OUT / 'sheets_p500_index.csv').exists():
        with open(OUT / 'sheets_p500_index.csv', 'x', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(idx[0])); w.writeheader(); [w.writerow(r) for r in idx]


if __name__ == '__main__':
    main()
