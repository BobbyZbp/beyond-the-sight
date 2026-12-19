"""PR3s baseline (b): VAE latents of the LOOK frames at each object's tokens (pixels through the Wan VAE, no transformer).
Card cards/PR3s_score_latent_probe.md; PROBE, exploratory; TRAIN dev only; CPU, one process, 2 threads.
Definition (fixed before any result was seen):
  - frames: the last 5 real look frames of the unit (model frames 16..20 of the 21 context frames, same real_frames() and the same
    832x480 canvas (x0 = 96, grey border) as the base clip), cropped (to save CPU: a full 832x480 5-frame encode takes 90 s at 2 threads) to the box of all the unit's object tokens
    plus a margin of 2 tokens (32 px) on each side, clipped to the 640 px content columns;
  - encoded as one fresh 5-frame clip by the VACE-1.3B Wan VAE (float32, latent_dist.mode()): latent frame 0 = model frame 16,
    latent frame 1 = model frames 17..20 (the look end); NO frame after the look end is used;
  - per object: the same tokens as pr3_extract.object_geometry (16 px tokens = 2 x 2 latent cells), feature = mean over the
    object's tokens of the 2 x 2 x 16 latent patch, both latent frames -> 2 x 16 x 4 = 128 dims.
Writes probes/pr3s/vae/p{k}/<scene__>.npz (objects, vfeat (n, 128) float32, obj_rc, idx check); skips units already written.
    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/video/bin/python pr3s_vae.py [--points 0,2] [--limit N]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '2'
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr3_extract as PX            # noqa: E402  (make_spec, object_geometry, E = sys_probe_curve)

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FEATS = OO + '/probes/pr3/feats'
OUT = OO + '/probes/pr3s/vae'
H, W, HP, WP, X0, NF, MARGIN = 480, 832, 30, 52, 96, 5, 2


def main():
    import torch
    torch.set_num_threads(2)
    from diffusers import AutoencoderKLWan
    ap = argparse.ArgumentParser(); ap.add_argument('--points', default='0,2'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    E = PX.E
    vae = AutoencoderKLWan.from_pretrained(E.MODELS['1.3B'], subfolder='vae', torch_dtype=torch.float32).eval()
    t0 = time.time(); n = 0
    for point in [int(x) for x in a.points.split(',')]:
        src = Path(FEATS) / ('p%d' % point); out = Path(OUT) / ('p%d' % point); out.mkdir(parents=True, exist_ok=True)
        for f in sorted(x for x in os.listdir(src) if x.endswith('.npz') and '.tmp' not in x):
            if (out / f).exists():
                continue
            z = np.load(src / f)
            scene = str(z['scene']); objs = [int(o) for o in z['objects']]
            spec = PX.make_spec(point, scene, objs)
            cam, idx, real = E.real_frames(spec)
            meta = json.load(open(Path(OO) / 'probes/pr3/clips' / ('p%d' % point) / f[:-4] / 'seed0/meta.json'))
            assert list(idx) == list(meta['real_frames_used']) and cam == str(z['camera']), scene
            assert len(real) == int(z['n_context']) == 21, (scene, len(real))
            vid, _, x0 = E.E.build(real, len(real), H, W)
            assert x0 == X0
            geo, _ = PX.object_geometry(spec, H, W, HP, WP)
            rc = np.array([g['rc'] for g in geo], float)
            assert [g['obj'] for g in geo] == objs
            assert np.allclose(np.nan_to_num(rc, nan=-1), np.nan_to_num(z['obj_rc'], nan=-1), atol=1e-6), scene
            tok = np.concatenate([np.array(g['idx']) for g in geo if g['idx'] is not None])
            ty, tx = np.divmod(tok, WP)
            r0, r1 = max(0, ty.min() - MARGIN), min(HP, ty.max() + 1 + MARGIN)
            c0, c1 = max(X0 // 16, tx.min() - MARGIN), min((X0 + 640) // 16, tx.max() + 1 + MARGIN)
            v = np.stack([np.asarray(fr) for fr in vid[-NF:]])[:, 16 * r0:16 * r1, 16 * c0:16 * c1].astype(np.float32) / 127.5 - 1.0
            x = torch.from_numpy(v).permute(3, 0, 1, 2)[None]
            with torch.no_grad():
                lat = vae.encode(x).latent_dist.mode()[0].numpy()          # (16, 2, 2 (r1-r0), 2 (c1-c0))
            assert lat.shape == (16, 2, 2 * (r1 - r0), 2 * (c1 - c0)), lat.shape
            V = np.full((len(objs), 128), np.nan, np.float32)
            for i, g in enumerate(geo):
                if g['idx'] is None:
                    continue
                ps = []
                for t in g['idx']:
                    a_, b_ = divmod(int(t), WP)
                    ry, cx = 2 * (a_ - r0), 2 * (b_ - c0)
                    ps.append(lat[:, :, ry:ry + 2, cx:cx + 2].reshape(-1))      # (16 * 2 * 2 * 2)
                V[i] = np.mean(ps, 0)
            tmp = out / (f[:-4] + '.tmp.npz')
            np.savez(tmp, objects=np.array(objs), vfeat=V, obj_rc=rc, scene=scene, point=point, frames_used=np.array(idx[-NF:]), box_tokens=np.array([r0, r1, c0, c1]),
                     look_end=spec['look_end'], definition='last 5 look frames, Wan VAE mode, crop = object token box + 2 tokens (within 640 px content), 2x2x16 x 2 latent frames')
            os.rename(tmp, out / f)
            n += 1
            print('+%d %s %d objs  %.0f s total' % (point, scene, len(objs), time.time() - t0), flush=True)
            if a.limit and n >= a.limit:
                return


if __name__ == '__main__':
    main()
