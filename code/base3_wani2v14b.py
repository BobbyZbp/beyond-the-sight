"""Card BL1 row WANI2V14B (decision.md C20, priority 2): Wan2.1-I2V-14B-480P (diffusers), image-to-video from ONE look frame.
Settings = the model card's diffusers example (README of revision b184e23a): CLIPVisionModel image encoder fp32, VAE fp32, pipeline bf16;
max_area 480*832 with the image's aspect ratio, sides floored to multiples of vae_scale_factor_spatial * patch_size = 16
-> 720x544 for camera A's 640x480; image.resize((width, height)); guidance_scale 5.0; num_inference_steps = pipeline default 50;
scheduler = the repo's UniPC config (flow_shift 3.0); the example's negative prompt (identical to e3_vace_continue.NEG); 16 fps.
Look frames accepted: 1 (camera A at the look end). Prompt: the base VACE prompt. Seeds via torch.Generator('cuda').manual_seed(seed).
Clip length (fixed before any clip): the base VACE row's own-gap rule on this model's time base: N = 1 + ceil(gap * 16 / 15),
rounded up to 4k+1 (the example's 81 frames would also cover every gap, max gap 73 real frames -> 78 model frames, at ~3-4x the cost;
the base row also used its own-gap length instead of the example's 81). Model frame 0 = the look-end image; read-out frame =
model frame round(gap * 16 / 15) (<= N - 1 for every recording), resized 720x544 -> 640x480 (PIL bicubic) to camera A's geometry.
    python base3_wani2v14b.py worker --tag JOB_HOST_gG [--hard-end EPOCH] [--dry standin|forever|tiny]
"""
import json
import math
import time

import numpy as np
from PIL import Image

import base3_lib as L

ROW = 'WANI2V14B'
MODEL_ID = 'Wan-AI/Wan2.1-I2V-14B-480P-Diffusers'
REVISION = 'b184e23a8a16b20f108f727c902e769e873ffc73'
FPS = 16.0
STEPS, GUIDANCE = 50, 5.0
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, "
       "low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
       "misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")
assert NEG == L.E.NEG
PRIOR_S = 300.0              # before the first clip is timed (estimate in methods/base3_rows.md)
LIMIT_S = 45 * 60
LOOK = '1 frame (image-to-video): camera A at the look end'
POINTS = (0, 2)
REUSE = {}
MOD = 16


def size_for(w=640, h=480, mod=MOD):
    ar = h / w; area = 480 * 832
    return round(np.sqrt(area * ar)) // mod * mod, round(np.sqrt(area / ar)) // mod * mod     # (height, width), the example's formula


def n_and_read(gap):
    ri = int(round(gap * FPS / L.FPS_REAL))
    n = 1 + int(math.ceil(gap * FPS / L.FPS_REAL)); n += (-(n - 1)) % 4
    return n, ri


def spec(point, scene, seed):
    s = L.EC.clip_spec(point, scene)
    n, ri = n_and_read(s['gap'])
    s.update(n_frames=n, readout_model_frame=ri, covers_t_return=ri <= n - 1, seed=seed, row='B3_' + ROW, prompt=L.PROMPT)
    return s


def load(dry):
    import torch
    if dry == 'tiny':
        return tiny_pipe(), 'cpu'
    if dry in ('standin', 'forever'):
        return L.StandIn(standin_frames, forever=(dry == 'forever')), 'cpu'
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from transformers import CLIPVisionModel
    image_encoder = CLIPVisionModel.from_pretrained(MODEL_ID, subfolder='image_encoder', torch_dtype=torch.float32, revision=REVISION)
    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder='vae', torch_dtype=torch.float32, revision=REVISION)
    pipe = WanImageToVideoPipeline.from_pretrained(MODEL_ID, vae=vae, image_encoder=image_encoder, torch_dtype=torch.bfloat16, revision=REVISION)
    assert pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1] == MOD
    return pipe.to('cuda'), 'cuda'


def tiny_pipe():
    """random-weight WanImageToVideoPipeline (real class and call path; tiny configs after diffusers' own pipeline tests)"""
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection
    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True])
    sch = UniPCMultistepScheduler.from_pretrained(MODEL_ID, subfolder='scheduler', revision=REVISION)
    tf = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=36, out_channels=16,
                               text_dim=32, freq_dim=256, ffn_dim=32, num_layers=2, cross_attn_norm=True, qk_norm='rms_norm_across_heads',
                               rope_max_seq_len=32, image_dim=4)
    enc = CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=4, projection_dim=4, num_hidden_layers=2, num_attention_heads=2,
                                                         image_size=32, intermediate_size=16, patch_size=1))
    proc = CLIPImageProcessor(crop_size=32, size=32)
    return WanImageToVideoPipeline(tokenizer=None, text_encoder=None, transformer=tf, vae=vae, scheduler=sch, image_encoder=enc,
                                   image_processor=proc)


def generate(pipe, dev, spec, od, limit_s, dry):
    import torch
    t1 = time.time()
    cam, idx, real = L.EC.real_frames(spec)
    assert idx[-1] == spec['look_end']
    N, ri = spec['n_frames'], spec['readout_model_frame']
    H, W = size_for()
    steps = STEPS
    if dry == 'tiny':
        H, W, N, steps = 32, 32, 9, 2; ri = min(ri, N - 1)
    image = Image.fromarray(real[-1]).resize((W, H))
    kw = dict(image=image, prompt=spec['prompt'], negative_prompt=NEG, height=H, width=W, num_frames=N, guidance_scale=GUIDANCE,
              num_inference_steps=steps, generator=torch.Generator(device=dev).manual_seed(spec['seed']), output_type='np')
    if dry == 'tiny':
        g_ = torch.Generator().manual_seed(0)
        kw.pop('prompt'); kw.pop('negative_prompt')
        kw.update(prompt_embeds=torch.randn(1, 16, 32, generator=g_), negative_prompt_embeds=torch.randn(1, 16, 32, generator=g_))

    def _cb(p_, i_, t_, ck):
        if time.time() - t1 > limit_s:
            raise L.ClipTimeout('clip passed %d s at step %d' % (limit_s, i_))
        return ck
    kw.update(callback_on_step_end=_cb)
    if dry in ('standin', 'forever'):
        from diffusers import WanImageToVideoPipeline
        bad = L.check_call(WanImageToVideoPipeline.__call__, kw)
        assert not bad, ('unknown call arguments', bad)
    frames = pipe(**kw).frames[0]
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    assert frames.shape[0] == N and frames.shape[1:3] == (H, W), frames.shape
    L.save_clip(frames, od, FPS, ri, lambda f: np.array(Image.fromarray(f).resize((640, 480), Image.BICUBIC)))
    sec = time.time() - t1
    (od / 'meta.json').write_text(json.dumps(dict(spec, camera=cam, look_frames_used=[idx[-1]], n_look_frames=1, model_fps=FPS, n_frames=N,
                                                  fps_real=L.FPS_REAL, height=H, width=W, steps=steps, guidance_scale=GUIDANCE,
                                                  negative_prompt='Wan default (= e3_vace_continue.NEG)', readout_model_frame=int(ri),
                                                  readout_real_frame_nominal=spec['look_end'] + ri * L.FPS_REAL / FPS,
                                                  model=MODEL_ID, revision=REVISION, dry=dry or False, clip_seconds=sec), indent=1))
    (od / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def standin_frames(spec, kw):
    """real camera A frames on this model's time base (frame 0 = look end), resized to the model size as the look image is"""
    cam = L.EC.real_frames(spec)[0]
    fr, _ = L.real_at(spec, cam, kw['num_frames'], 0, FPS)
    return np.stack([np.asarray(Image.fromarray(f).resize((kw['width'], kw['height']))) for f in fr]).astype(np.float32) / 255.0


if __name__ == '__main__':
    L.main(__import__(__name__))
