"""Card BL2 (B) row LTXV (decision.md C20 conventions; fallback third family): LTX-Video 2B v0.9.5 (Lightricks), ungated, OpenRAIL-M
licence file in the repo (ltx-video-2b-v0.9.5.license.txt: commercial and research use allowed, Attachment A use restrictions only).
Pipeline: diffusers LTXConditionPipeline (the pipeline that conditions on several frames), settings = its released example for this
checkpoint (diffusers EXAMPLE_DOC_STRING, "Lightricks/LTX-Video-0.9.5"): bf16, width 768, height 512, num_inference_steps 40, the
example's negative prompt; everything else at the pipeline defaults (guidance_scale 3, frame_rate 25, image_cond_noise_scale 0.15,
decode_timestep 0.0, strength 1.0); the repo's FlowMatchEuler scheduler config. Prompt: the base VACE prompt. Seed 0 only (card BL2).
LOOK FRAMES: all of them (3 at +0, 5 at +2: the seen item's frames, consecutive real frames ending at look_end), each passed as ONE
image condition (LTXVideoCondition(image, frame_index)) at its own model frame m_j = round((t_j - t_first) * 25 / 15), i.e.
+0 -> model frames [0, 2, 3], +2 -> [0, 2, 3, 5, 7]. Why not one video condition: the pipeline trims a conditioning video to
(n - 1) // 8 * 8 + 1 frames FROM ITS START, so a 3- or 5-frame video would keep only the OLDEST look frame. The frame at index 0 is
the pipeline's hard (latent-replacing) condition; the others are its keyframe conditions (extra tokens at their time position).
Time base: 25 fps (pipeline frame_rate default); model frame i <-> real frame t_first + i * 15 / 25. Model frame i0 = m_last = the
look end. Clip length N = i0 + 1 + ceil(gap * 25 / 15), rounded up to 8k + 1 (the own-gap rule of the I2V rows); read-out frame
ri = i0 + round(gap * 25 / 15) (within 1/50 s of t_return).
Geometry: base3_place (camera A 640x480 scaled to height 512 -> 683x512, centred on a 768x512 grey-128 canvas, as the base VACE row's
centred canvas); read-out = centre 683x512 crop resized to 640x480.
    python base3_ltxv.py worker --tag JOB_HOST_gG [--hard-end EPOCH] [--dry standin|forever|tiny]
"""
import json
import math
import sys
import time

# The repo's T5 tokenizer is a bare spiece.model, as COGVX5BI2V's: transformers 5.x needs protobuf to convert it (card BL2 fix of
# COGVX5BI2V; protobuf 7.37.0 in deps/cog_protobuf). First on the path, before anything imports transformers.
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/cog_protobuf')

import numpy as np
from PIL import Image

import base3_lib as L
import base3_place as P

ROW = 'LTXV'
MODEL_ID = 'Lightricks/LTX-Video-0.9.5'
REVISION = 'e58e28c39631af4d1468ee57a853764e11c1d37e'
FPS = 25.0
STEPS, H, W = 40, 512, 768
GUIDANCE = 3.0               # pipeline default (not passed)
NEG = 'worst quality, inconsistent motion, blurry, jittery, distorted'
PRIOR_S = 90.0               # ESTIMATE (no model-card figure for this pipeline): 2B DiT, 40 steps with CFG, 768x512, 65-137 frames on A100
LIMIT_S = 45 * 60
LOOK = 'all look frames (3 at +0, 5 at +2), one image condition each at model frame round((t - t_first) * 25 / 15)'
POINTS = (0, 2)
SEEDS = (0,)
REUSE = {}


def spec(point, scene, seed):
    s = L.EC.clip_spec(point, scene)
    lf = P.look_frames(point, scene)
    assert lf[-1] == s['look_end'] and lf == list(range(lf[0], lf[-1] + 1)), (scene, lf)
    m = [int(round((t - lf[0]) * FPS / L.FPS_REAL)) for t in lf]
    assert len(set(m)) == len(m), m
    i0 = m[-1]
    n = i0 + 1 + int(math.ceil(s['gap'] * FPS / L.FPS_REAL))
    n += (-(n - 1)) % 8
    ri = i0 + int(round(s['gap'] * FPS / L.FPS_REAL))
    s.update(n_frames=n, look_frames=lf, look_model_frames=m, look_end_model_frame=i0, readout_model_frame=ri,
             covers_t_return=ri <= n - 1, seed=seed, row='B3_' + ROW, prompt=L.PROMPT)
    return s


def load(dry):
    import torch
    if dry == 'tiny':
        return tiny_pipe(), 'cpu'
    if dry in ('standin', 'forever'):
        return L.StandIn(standin_frames, forever=(dry == 'forever')), 'cpu'
    from diffusers import LTXConditionPipeline
    pipe = LTXConditionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, revision=REVISION)
    return pipe.to('cuda'), 'cuda'


def tiny_pipe():
    """random-weight LTXConditionPipeline (real classes and call path; tiny configs after diffusers' own pipeline tests)"""
    import torch
    from diffusers import AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXConditionPipeline, LTXVideoTransformer3DModel
    torch.manual_seed(0)
    tf = LTXVideoTransformer3DModel(in_channels=8, out_channels=8, patch_size=1, patch_size_t=1, num_attention_heads=4, attention_head_dim=8,
                                    cross_attention_dim=32, num_layers=1, caption_channels=32)
    vae = AutoencoderKLLTXVideo(in_channels=3, out_channels=3, latent_channels=8, block_out_channels=(8, 8, 8, 8),
                                decoder_block_out_channels=(8, 8, 8, 8), layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1, 1),
                                spatio_temporal_scaling=(True, True, False, False), decoder_spatio_temporal_scaling=(True, True, False, False),
                                decoder_inject_noise=(False, False, False, False, False), upsample_residual=(False, False, False, False),
                                upsample_factor=(1, 1, 1, 1), timestep_conditioning=False, patch_size=1, patch_size_t=1,
                                encoder_causal=True, decoder_causal=False)
    vae.use_framewise_encoding = False; vae.use_framewise_decoding = False
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL_ID, subfolder='scheduler', revision=REVISION)
    return LTXConditionPipeline(scheduler=sch, vae=vae, text_encoder=None, tokenizer=None, transformer=tf)


def generate(pipe, dev, spec, od, limit_s, dry):
    import torch
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    t1 = time.time()
    cam = L.EC.real_frames(spec)[0]
    N, ri, h, w, steps, m = spec['n_frames'], spec['readout_model_frame'], H, W, STEPS, spec['look_model_frames']
    if dry == 'tiny':
        N, h, w, steps = 9, 32, 32, 2; ri = min(ri, N - 1)
    conds = [LTXVideoCondition(image=Image.fromarray(P.place(P.rgb(spec['scene'], cam, t), h, w)), frame_index=int(mj))
             for t, mj in zip(spec['look_frames'], m)]
    kw = dict(conditions=conds, prompt=spec['prompt'], negative_prompt=NEG, width=w, height=h, num_frames=N, num_inference_steps=steps,
              generator=torch.Generator(device=dev).manual_seed(spec['seed']), output_type='np')
    if dry == 'tiny':
        g_ = torch.Generator().manual_seed(0)
        kw.pop('prompt'); kw.pop('negative_prompt')
        kw.update(prompt_embeds=torch.randn(1, 16, 32, generator=g_), prompt_attention_mask=torch.ones(1, 16, dtype=torch.long),
                  negative_prompt_embeds=torch.randn(1, 16, 32, generator=g_), negative_prompt_attention_mask=torch.ones(1, 16, dtype=torch.long))

    def _cb(p_, i_, t_, ck):
        if time.time() - t1 > limit_s:
            raise L.ClipTimeout('clip passed %d s at step %d' % (limit_s, i_))
        return ck
    kw.update(callback_on_step_end=_cb)
    if dry in ('standin', 'forever'):
        from diffusers import LTXConditionPipeline
        bad = L.check_call(LTXConditionPipeline.__call__, kw)
        assert not bad, ('unknown call arguments', bad)
    frames = pipe(**kw).frames[0]
    frames = (np.clip(np.asarray(frames), 0, 1) * 255).astype(np.uint8)
    assert frames.shape[0] == N and frames.shape[1:3] == (h, w), frames.shape
    L.save_clip(frames, od, FPS, ri, lambda f: P.unplace(f, h, w))
    sec = time.time() - t1
    (od / 'meta.json').write_text(json.dumps(dict(spec, camera=cam, look_frames_used=list(spec['look_frames']), n_look_frames=len(spec['look_frames']),
                                                  look_model_frames_used=[int(x) for x in m], model_fps=FPS, n_frames=N, fps_real=L.FPS_REAL,
                                                  height=h, width=w, steps=steps, guidance_scale=GUIDANCE, negative_prompt=NEG,
                                                  placement='centred, aspect kept, grey 128 bands: %s' % (P.geom(h, w),),
                                                  readout_model_frame=int(ri),
                                                  readout_real_frame_nominal=spec['look_frames'][0] + ri * L.FPS_REAL / FPS,
                                                  model=MODEL_ID, revision=REVISION, dry=dry or False, clip_seconds=sec), indent=1))
    (od / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def standin_frames(spec, kw):
    """camera A's real frames on LTXV's time base through this module's own layout code: model frame i <-> look_end + (i - i0) * 15 / 25"""
    cam = L.EC.real_frames(spec)[0]
    fr, _ = L.real_at(spec, cam, kw['num_frames'], spec['look_end_model_frame'], FPS)
    return np.stack([P.place(f, kw['height'], kw['width']) for f in fr]).astype(np.float32) / 255.0


if __name__ == '__main__':
    L.main(__import__(__name__))
