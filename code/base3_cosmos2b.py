"""Card BL2 (A) row COSMOS2B (decision.md C20 conventions): NVIDIA Cosmos-Predict2-2B-Video2World, diffusers Cosmos2VideoToWorldPipeline.
WEIGHTS GATED (owner's click pending, see code/cosmos_access_then_download.py and jobs/bts_logs/COSMOS_READY); built and CPU-dry-tested
from the diffusers 0.43 source and the public example only. REVISION is pinned to the revision seen by the access check (f50c09f5).
Settings = the pipeline defaults / its released example (diffusers EXAMPLE_DOC_STRING: bf16, image/video + prompt + negative prompt, the
example's negative prompt is the pipeline's DEFAULT_NEGATIVE_PROMPT, so it is left at the default): height 704, width 1280, num_frames
93, num_inference_steps 35, guidance_scale 7.0, fps 16, sigma_conditioning 1e-4, max_sequence_length 512. Prompt: the base VACE prompt.
Seed 0 only (card BL2).
SAFETY CHECKER: left at the pipeline default (ON; the pipeline refuses to run without it). diffusers builds cosmos_guardrail's
CosmosSafetyChecker() (package 0.3.2, checkpoint nvidia/Cosmos-1.0-Guardrail, gated, plus Qwen/Qwen3Guard-Gen-0.6B): prompt ->
blocklist + Qwen3Guard (unsafe -> ValueError); video -> RetinaFace face pixelation only (the video content filter is disabled in
0.3.2); check_video_safety returns None only for an unsafe video. This module does NOT change it; it OBSERVES it: the decoded frames
going into check_video_safety are compared with the frames coming out, meta.json gets guardrail = {blocked, changed_pixel_frac}, and a
blocked video makes the clip FAILED ("guardrail blocked").
LOOK FRAMES: the pipeline conditions (n - 1) // 4 + 1 latent frames of the video it is given, i.e. the FIRST ((n - 1) // 4) * 4 + 1
pixel frames (Wan VAE, temporal factor 4: latent 0 = frame 0, latent k = frames 4k-3..4k). So of the look frames: +2 (5 frames) -> all
5 used (2 conditioned latents); +0 (3 frames) -> only 1 would be kept, and it would be the OLDEST one; so at +0 the pipeline gets the
look-end frame alone (image input, 1 of 3 look frames used). The frames given = the LAST n_eff look frames, which equal camera A
resampled 15 -> 16 fps at the look end (asserted). Model frame i0 = n_eff - 1 is the look end; time base 16 fps; model frame i <->
real frame look_end + (i - i0) * 15 / 16. Clip length fixed at the default 93 frames (covers every gap: max read frame 82); read-out
frame ri = i0 + round(gap * 16 / 15).
Geometry: base3_place (camera A 640x480 scaled to height 704 -> 939x704, centred on a 1280x704 grey-128 canvas; read-out = centre
939x704 crop resized to 640x480).
    python base3_cosmos2b.py worker --tag JOB_HOST_gG [--hard-end EPOCH] [--dry standin|forever|tiny]
"""
import json
import sys
import time

# cosmos_guardrail 0.3.2 and its missing deps (better-profanity, nltk, retinaface-py, opencv-python-headless, attrs), installed with
# pip --no-deps --target into deps/cosmos_guardrail (env/video unchanged); protobuf as COGVX5BI2V / LTXV (T5 tokenizer). Both first on
# the path BEFORE diffusers is imported (diffusers caches is_cosmos_guardrail_available at import).
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/cosmos_guardrail')
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/cog_protobuf')

import numpy as np
from PIL import Image

import base3_lib as L
import base3_place as P

ROW = 'COSMOS2B'
MODEL_ID = 'nvidia/Cosmos-Predict2-2B-Video2World'
REVISION = 'f50c09f5d8ab133a90cac3f4886a6471e9ba3f18'
FPS = 16.0
STEPS, GUIDANCE, N_FRAMES, H, W = 35, 7.0, 93, 704, 1280
T_VAE = 4
PRIOR_S = 400.0              # ESTIMATE only (model card gated, unread): 2B DiT, 35 steps with CFG, 93 frames at 1280x704
LIMIT_S = 45 * 60
LOOK = 'pipeline keeps the first ((n-1)//4)*4+1 frames: +2 -> all 5 look frames; +0 -> the look-end frame only (1 of 3)'
POINTS = (0, 2)
SEEDS = (0,)
REUSE = {}


def n_eff(n):
    return ((n - 1) // T_VAE) * T_VAE + 1


def spec(point, scene, seed):
    s = L.EC.clip_spec(point, scene)
    lf = P.look_frames(point, scene)
    assert lf[-1] == s['look_end'] and lf == list(range(lf[0], lf[-1] + 1)), (scene, lf)
    ne = n_eff(len(lf))
    used = lf[-ne:]
    assert used == [int(round(s['look_end'] - k * L.FPS_REAL / FPS)) for k in range(ne)][::-1], used   # = camera A at 16 fps
    i0 = ne - 1
    ri = i0 + int(round(s['gap'] * FPS / L.FPS_REAL))
    s.update(n_frames=N_FRAMES, look_frames=lf, look_frames_used=used, look_end_model_frame=i0, readout_model_frame=ri,
             covers_t_return=ri <= N_FRAMES - 1, seed=seed, row='B3_' + ROW, prompt=L.PROMPT)
    return s


class _NoopChecker:
    """tiny dry test only (the real class is not installed and its checkpoint is gated): same methods, changes nothing"""
    def to(self, *a, **k):
        return self

    def check_text_safety(self, p):
        return True

    def check_video_safety(self, v):
        return v


def load(dry):
    import torch
    if dry == 'tiny':
        return tiny_pipe(), 'cpu'
    if dry in ('standin', 'forever'):
        return L.StandIn(standin_frames, forever=(dry == 'forever')), 'cpu'
    from diffusers import Cosmos2VideoToWorldPipeline
    pipe = Cosmos2VideoToWorldPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, revision=REVISION)   # default safety checker
    assert pipe.vae_scale_factor_temporal == T_VAE, pipe.vae_scale_factor_temporal
    assert pipe.safety_checker is not None
    return pipe.to('cuda'), 'cuda'


def tiny_pipe():
    """random-weight Cosmos2VideoToWorldPipeline (real classes and call path; tiny configs after diffusers' own pipeline tests)"""
    import torch
    from diffusers import AutoencoderKLWan, Cosmos2VideoToWorldPipeline, CosmosTransformer3DModel, FlowMatchEulerDiscreteScheduler
    torch.manual_seed(0)
    tf = CosmosTransformer3DModel(in_channels=16 + 1, out_channels=16, num_attention_heads=2, attention_head_dim=16, num_layers=2, mlp_ratio=2,
                                  text_embed_dim=32, adaln_lora_dim=4, max_size=(4, 32, 32), patch_size=(1, 2, 2), rope_scale=(2.0, 1.0, 1.0),
                                  concat_padding_mask=True, extra_pos_embed_type='learnable')
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True])
    sch = FlowMatchEulerDiscreteScheduler(use_karras_sigmas=True)
    p = Cosmos2VideoToWorldPipeline(text_encoder=None, tokenizer=None, transformer=tf, vae=vae, scheduler=sch, safety_checker=_NoopChecker())
    assert p.vae_scale_factor_temporal == T_VAE
    return p


def generate(pipe, dev, spec, od, limit_s, dry):
    import torch
    t1 = time.time()
    cam = L.EC.real_frames(spec)[0]
    N, ri, h, w, steps = N_FRAMES, spec['readout_model_frame'], H, W, STEPS
    if dry == 'tiny':
        N, h, w, steps = 9, 32, 32, 2; ri = min(ri, N - 1)
    imgs = [Image.fromarray(P.place(P.rgb(spec['scene'], cam, t), h, w)) for t in spec['look_frames_used']]
    kw = dict(prompt=spec['prompt'], height=h, width=w, num_frames=N, num_inference_steps=steps, guidance_scale=GUIDANCE,
              generator=torch.Generator(device=dev).manual_seed(spec['seed']), output_type='np')
    kw.update(image=imgs[0]) if len(imgs) == 1 else kw.update(video=imgs)
    if dry == 'tiny':
        g_ = torch.Generator().manual_seed(0)
        kw.pop('prompt')
        kw.update(prompt_embeds=torch.randn(1, 16, 32, generator=g_), negative_prompt_embeds=torch.randn(1, 16, 32, generator=g_))

    def _cb(p_, i_, t_, ck):
        if time.time() - t1 > limit_s:
            raise L.ClipTimeout('clip passed %d s at step %d' % (limit_s, i_))
        return ck
    kw.update(callback_on_step_end=_cb)
    if dry in ('standin', 'forever'):
        from diffusers import Cosmos2VideoToWorldPipeline
        bad = L.check_call(Cosmos2VideoToWorldPipeline.__call__, kw)
        assert not bad, ('unknown call arguments', bad)
    guard = dict(checker=type(getattr(pipe, 'safety_checker', None)).__name__, setting='pipeline default (on), observed only')
    sc = getattr(pipe, 'safety_checker', None)
    if sc is not None and hasattr(sc, 'check_video_safety'):
        orig = sc.check_video_safety

        def observe(v):
            out = orig(v)
            guard['blocked'] = out is None
            guard['changed_pixel_frac'] = None if out is None else float(np.any(np.asarray(out) != np.asarray(v), axis=-1).mean())
            return out
        sc.check_video_safety = observe
    try:
        frames = pipe(**kw).frames[0]
    except Exception:
        if guard.get('blocked'):
            raise RuntimeError('guardrail blocked the video (check_video_safety returned None); default checker kept on')
        raise
    finally:
        if sc is not None and 'check_video_safety' in getattr(sc, '__dict__', {}):
            del sc.check_video_safety
    frames = (np.clip(np.asarray(frames), 0, 1) * 255).astype(np.uint8)
    assert frames.shape[0] == N and frames.shape[1:3] == (h, w), frames.shape
    L.save_clip(frames, od, FPS, ri, lambda f: P.unplace(f, h, w))
    sec = time.time() - t1
    (od / 'meta.json').write_text(json.dumps(dict(spec, camera=cam, look_frames_used=list(spec['look_frames_used']),
                                                  n_look_frames=len(spec['look_frames_used']), n_look_frames_available=len(spec['look_frames']),
                                                  model_fps=FPS, n_frames=N, fps_real=L.FPS_REAL, height=h, width=w, steps=steps,
                                                  guidance_scale=GUIDANCE, negative_prompt='pipeline DEFAULT_NEGATIVE_PROMPT (= the example\'s)',
                                                  placement='centred, aspect kept, grey 128 bands: %s' % (P.geom(h, w),), guardrail=guard,
                                                  readout_model_frame=int(ri),
                                                  readout_real_frame_nominal=spec['look_end'] + (ri - spec['look_end_model_frame']) * L.FPS_REAL / FPS,
                                                  model=MODEL_ID, revision=REVISION, dry=dry or False, clip_seconds=sec), indent=1))
    (od / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def standin_frames(spec, kw):
    """camera A's real frames on COSMOS2B's time base through this module's own layout code: model frame i <-> look_end + (i - i0) * 15 / 16"""
    cam = L.EC.real_frames(spec)[0]
    fr, _ = L.real_at(spec, cam, kw['num_frames'], spec['look_end_model_frame'], FPS)
    return np.stack([P.place(f, kw['height'], kw['width']) for f in fr]).astype(np.float32) / 255.0


if __name__ == '__main__':
    L.main(__import__(__name__))
