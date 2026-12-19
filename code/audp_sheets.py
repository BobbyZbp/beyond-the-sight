"""Card AUD-P (decision.md C70 E3): blind RE-AUDIT sheets of the method's POST-FIX pictures.
Copy of pa3_sheets_partA.py (the builder of the audited C45/C49 part-A sheets). Sheet drawing (hsv_s, scored, outline, panel,
font, CH, the per-object sheet and the per-clip frame sheet, pages of 6 and of 2) is unchanged. Changed:
  - T0_SYS row -> METHOD_POSTFIX: devfix/fold0/t0/T0_SYSM/p0/s0/<scene__>/<camera>/<t_return:05d>.png
    (future 1 = T0_SYSM sample 0; test_pipeline.py line 551 builds this path; devfix_assemble.py turns its read-out into
    devfix/oo/T3r4/T0_SYS_p0.json, the METHOD row of tables/postfix/R1_which_objects_fall.csv)
  - ids: numpy default_rng(1218) (not secrets); order: the same rng; items are RENDERED in shuffled order and every output file
    gets one common mtime, so neither name, listing order nor time stamp reveals the row
  - outputs: audit_postfix/sheets/ (anonymous PNGs, pages, order lists only); key: audit_postfix/KEY_DO_NOT_OPEN.json
No read-out call, truth, state or belief file is loaded. Prints counts only (never the mapping).
    PYTHONPATH= OMP_NUM_THREADS=2 $B/env/video/bin/python audp_sheets.py
"""
import glob
import hashlib
import json
import os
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
ROOT = Path(OO + '/audit_postfix')
OUT = ROOT / 'sheets'
KEY = ROOT / 'KEY_DO_NOT_OPEN.json'
CH = 260  # crop panel height in pixels
MTIME = 1797552000  # one common time stamp for every output file (2026-12-18 00:00 UTC)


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


def pages(ids, src, folder, prefix, per=6):
    folder.mkdir(parents=True, exist_ok=True)
    F = font(28)
    for n in range(0, len(ids), per):
        ims = [Image.open(src / (i + '.png')) for i in ids[n:n + per]]
        W = max(im.width for im in ims) + 10
        P = Image.new('RGB', (W, sum(im.height + 40 for im in ims)), 'white')
        y = 0; d = ImageDraw.Draw(P)
        for i, im in zip(ids[n:n + per], ims):
            d.text((5, y + 4), '[%d] %s' % (ids.index(i) + 1, i), fill=(0, 0, 0), font=F)
            P.paste(im, (5, y + 36)); y += im.height + 40
        o = folder / ('page_%s_%03d.png' % (prefix, n // per + 1))
        P.save(o); os.utime(o, (MTIME, MTIME))


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    assert not OUT.exists() and not KEY.exists(), 'outputs exist; refusing to overwrite'
    units = []
    for f in sorted(glob.glob(UNITS)):
        u = json.load(open(f))
        units.append((u['scene'], str(u['camera']), int(u['t_turn']), int(u['t_return'])))
    assert len(units) == 23, len(units)
    rng = np.random.default_rng(1218)
    # ---- pass 1: load frames, list items (nothing written yet)
    clips, items, missing, resized = [], [], [], 0
    for s, cam, tt, tr in units:
        seq = g.Seq(s)
        A = sm.Cam(seq, cam, tt)
        H, W = A.rgb.shape[:2]
        ss = s.replace('/', '__')
        src = {'REAL': 'gs_cache Cam(%s, %s, %d).rgb' % (s, cam, tr),
               'BASE': OO + '/jobs/run_video/clips/p0/%s/seed0/readout_frame.png' % ss,
               'METHOD_POSTFIX': OO + '/devfix/fold0/t0/T0_SYSM/p0/s0/%s/%s/%05d.png' % (ss, cam, tr)}
        frames = {'REAL': sm.Cam(seq, cam, tr).rgb[..., :3]}
        assert (Path(src['BASE']).parent / 'FINISHED').exists(), s
        for row in ('BASE', 'METHOD_POSTFIX'):
            if not os.path.exists(src[row]):
                missing.append((row, s)); continue
            frames[row] = np.array(Image.open(src[row]))[..., :3]
        pins = sorted(k for k in seq.object_ids if seq.types.get(k) != 'ball')
        pins = [k for k in pins if scored(A, k)]
        for row, F in frames.items():
            if F.shape != A.rgb.shape:
                F = np.array(Image.fromarray(F).resize((W, H), Image.BILINEAR)); resized += 1
            c = dict(row=row, scene=s, camera=cam, t_turn=tt, t_return=tr, source=src[row],
                     source_sha256=(sha(src[row]) if row != 'REAL' else None), A=A, F=F)
            clips.append(c)
            for k in pins:
                items.append(dict(clip=c, object=int(k)))
    assert not missing and resized == 0, (missing, resized)
    # ---- anonymous ids (default_rng(1218)), unique across sheets and clips
    used = set()

    def nid():
        while True:
            x = '%06x' % int(rng.integers(0, 16 ** 6))
            if x not in used:
                used.add(x); return x
    for it in items:
        it['id'] = nid()
    for c in clips:
        c['id'] = nid()
    order = [items[j]['id'] for j in rng.permutation(len(items))]
    corder = [clips[j]['id'] for j in rng.permutation(len(clips))]
    byid = {it['id']: it for it in items}
    cbyid = {c['id']: c for c in clips}
    # ---- pass 2: render in shuffled order
    sd, fd = OUT / 'sheets_src', OUT / 'frames_src'
    sd.mkdir(parents=True); fd.mkdir(parents=True)
    for i in order:
        it = byid[i]; c = it['clip']; A, F, k = c['A'], c['F'], it['object']
        H, W = A.rgb.shape[:2]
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
        o = sd / (i + '.png'); Sh.save(o); os.utime(o, (MTIME, MTIME))
    for i in corder:
        c = cbyid[i]; A, F = c['A'], c['F']; W = A.rgb.shape[1]
        S = Image.new('RGB', (2 * W + 10, A.rgb.shape[0]), 'white'); S.paste(Image.fromarray(A.rgb), (0, 0)); S.paste(Image.fromarray(F), (W + 10, 0))
        o = fd / (i + '.png'); S.save(o); os.utime(o, (MTIME, MTIME))
    pages(order, sd, OUT / 'pages', 'sheets', 6)
    pages(corder, fd, OUT / 'pages_frames', 'frames', 2)
    for name, lst in (('order_sheets.txt', order), ('order_frames.txt', corder)):
        o = OUT / name
        with open(o, 'x') as fh:
            fh.write('\n'.join(lst) + '\n')
        os.utime(o, (MTIME, MTIME))
    for d in (sd, fd, OUT / 'pages', OUT / 'pages_frames', OUT):
        os.utime(d, (MTIME, MTIME))
    key = dict(card='AUD-P (decision.md C70 E3)', builder=OO + '/code/audp_sheets.py', rng='numpy default_rng(1218)',
               rows={'REAL': 'real return frame', 'BASE': 'base VACE-1.3B seed 0 readout_frame.png',
                     'METHOD_POSTFIX': 'method future 1 post-fix scene-memory picture (devfix T0_SYSM p0 s0)'},
               sheets=[dict(sheet=i, row=byid[i]['clip']['row'], scene=byid[i]['clip']['scene'], object=byid[i]['object'],
                            clip=byid[i]['clip']['id']) for i in order],
               clips=[dict(clip=i, **{x: cbyid[i][x] for x in ('row', 'scene', 'camera', 't_turn', 't_return', 'source',
                                                                 'source_sha256')}) for i in corder])
    with open(KEY, 'x') as fh:
        json.dump(key, fh, indent=1)
    print('recordings', len(units), 'sheets', len(items), 'clips', len(clips), 'unique ids', len(used), 'missing', len(missing),
          'resized', resized, 'per-row sheets', {r: sum(x['clip']['row'] == r for x in items) for r in ('REAL', 'BASE', 'METHOD_POSTFIX')})


if __name__ == '__main__':
    main()
