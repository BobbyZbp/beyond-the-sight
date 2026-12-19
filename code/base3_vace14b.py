"""Card BL1 row VACE14B (decision.md C20): Wan2.1-VACE-14B, the base VACE row's pipeline with the 14B checkpoint.
The clip code IS e3_curve.generate_clip / load_pipe (model '14B'), the code that made the existing 14B +0 clips
(jobs/run_b14/clips14b/p0, 126 recordings x seeds 0-1, reused as the +0 half of this row). Only +2 is staged here.
Settings (= base VACE row = the model card's diffusers example: 30 steps, guidance 5.0, UniPC flow_shift 3.0 for 480P from the repo's
scheduler config, Wan default negative prompt): 832x480 canvas (camera A 640x480 centred, grey bands masked), up to 21 look frames
(KEEP) of camera A resampled 15 -> 16 fps up to the look end (mask 0), the rest generated; clip length = 21 + frames covering the
recording's own gap, rounded up to 4k+1; read-out frame = model frame len(look) - 1 + round(gap * 16 / 15), centre crop.
    python base3_vace14b.py worker --tag JOB_HOST_gG [--hard-end EPOCH] [--dry standin|forever|tiny]
    python base3_vace14b.py requeue [--failed]
"""
import base3_lib as L

ROW = 'VACE14B'
MODEL_ID = 'Wan-AI/Wan2.1-VACE-14B-diffusers'
REVISION = 'db79b90c60bbb45ceec9e41b9d5a4df934538ac4'
FPS = 16.0
PRIOR_S = 300.0              # s per clip before the first is timed: run_b14 +0 median 277 s, first clip 313.6 s (A100-80GB)
LIMIT_S = 45 * 60            # per-clip absolute limit (run_b14 max 919 s)
LOOK = 'up to 21 model frames (KEEP) of camera A, 15 -> 16 fps, ending at the look end (VACE takes a frame sequence)'
POINTS = (2,)                # +0 reused from jobs/run_b14/clips14b/p0
REUSE = {0: L.OO + '/jobs/run_b14/clips14b'}


def spec(point, scene, seed):
    s = dict(L.EC.clip_spec(point, scene), seed=seed, model='14B', row='B3_' + ROW, prompt=L.PROMPT)
    s['readout_model_frame'] = min(21 - 1 + int(round(s['gap'] * FPS / L.FPS_REAL)), s['n_frames'] - 1)   # if all 21 look frames exist
    s['covers_t_return'] = 21 - 1 + int(round(s['gap'] * FPS / L.FPS_REAL)) <= s['n_frames'] - 1
    return s


def load(dry):
    import torch
    if dry == 'tiny':
        return L.E.tiny_pipe(), 'cpu'
    if dry in ('standin', 'forever'):
        return L.StandIn(standin_frames, forever=(dry == 'forever')), 'cpu'
    pipe, dev = L.EC.load_pipe(False, '14B')
    assert L.EC.MODELS['14B'] == MODEL_ID
    return pipe, dev


def generate(pipe, dev, spec, od, limit_s, dry):
    """e3_curve.generate_clip unchanged (dry 'tiny' = its own --dry path: tiny random VACE, 17 frames at 160x96).
    Stand-ins run its full-resolution path (832x480, n_frames) with the stand-in in place of the pipeline."""
    return L.EC.generate_clip(pipe, dev, spec, spec['seed'], od, dry == 'tiny', limit_s=limit_s, model='14B')


def standin_frames(spec, kw):
    """real camera A frames on VACE's time base, on the same 832x480 canvas (E.build): model frame i <-> look_end + (i - (nk-1))*15/16"""
    import numpy as np
    msk = kw['mask']; N, H, W = kw['num_frames'], kw['height'], kw['width']
    nk = sum(int(np.asarray(m).max() == 0 or np.asarray(m)[:, (W - 640) // 2:(W - 640) // 2 + 640].max() == 0) for m in msk)
    cam = L.EC.real_frames(spec)[0]
    fr, _ = L.real_at(spec, cam, N, nk - 1, FPS)
    vid, _, _ = L.E.build(fr, N, H, W)
    return np.stack([np.asarray(v) for v in vid]).astype(np.float32) / 255.0


if __name__ == '__main__':
    L.main(__import__(__name__))
