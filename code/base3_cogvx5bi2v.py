"""Card BL1 row COGVX5BI2V (decision.md C20, priority 3): CogVideoX-5B-I2V (zai-org, = THUDM/CogVideoX-5b-I2V), image-to-video from
ONE look frame. Settings = the model card's diffusers example (README of revision a6f0f485): pipeline bf16; vae.enable_tiling(),
vae.enable_slicing(); num_inference_steps 50, num_frames 49, guidance_scale 6, num_videos_per_prompt 1; no negative prompt (pipeline
default); the repo's CogVideoXDDIM scheduler config; 8 fps; 720x480 ("no support for other resolutions", model card). The example's
enable_sequential_cpu_offload() is a memory option only (same computation); here the pipeline is moved to the GPU instead
(model card: without the memory optimisations inference is ~10 % faster, peak memory higher).
Look frames accepted: 1 (camera A at the look end, resized 640x480 -> 720x480). Prompt: the base VACE prompt.
Clip length: fixed by the model, 49 frames = 6.0 s at 8 fps (learned positional embeddings, sample_frames 49); covers every gap
(max 73 real frames -> model frame 39). Model frame 0 = the look-end image; read-out frame = model frame round(gap * 8 / 15)
(time resolution 1/8 s: the frame read is within 1/16 s = ~1 real frame of t_return), resized 720x480 -> 640x480 (PIL bicubic).
    python base3_cogvx5bi2v.py worker --tag JOB_HOST_gG [--hard-end EPOCH] [--dry standin|forever|tiny]
"""
import json
import sys
import time

# Card BL2: the repo's T5 tokenizer is a bare spiece.model; transformers 5.x converts it with SentencePieceExtractor, which needs
# protobuf (absent from env/video -> fell through to the tiktoken reader -> ValueError, smoke 63066291). protobuf 7.37.0 installed (the transformers pb2 gencode is 7.36.1; runtime must be >= it)
# for this row only (pip --no-deps --target); put first on the path BEFORE anything imports transformers (its availability check is
# cached). The other rows' env is unchanged.
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/cog_protobuf')

import numpy as np
from PIL import Image

import base3_lib as L

ROW = 'COGVX5BI2V'
MODEL_ID = 'zai-org/CogVideoX-5b-I2V'
REVISION = 'a6f0f4858a8395e7429d82493864ce92bf73af11'
FPS = 8.0
STEPS, GUIDANCE, N_FRAMES, H, W = 50, 6.0, 49, 480, 720
PRIOR_S = 200.0              # model card: single A100 ~180 s (50 steps, with memory optimisations; ~10 % faster without)
LIMIT_S = 45 * 60
LOOK = '1 frame (image-to-video): camera A at the look end'
POINTS = (0, 2)
REUSE = {}


def spec(point, scene, seed):
    s = L.EC.clip_spec(point, scene)
    ri = int(round(s['gap'] * FPS / L.FPS_REAL))
    s.update(n_frames=N_FRAMES, readout_model_frame=ri, covers_t_return=ri <= N_FRAMES - 1, seed=seed, row='B3_' + ROW, prompt=L.PROMPT)
    return s


def load(dry):
    import torch
    if dry == 'tiny':
        return tiny_pipe(), 'cpu'
    if dry in ('standin', 'forever'):
        return L.StandIn(standin_frames, forever=(dry == 'forever')), 'cpu'
    from diffusers import CogVideoXImageToVideoPipeline
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, revision=REVISION)
    pipe.vae.enable_tiling(); pipe.vae.enable_slicing()
    return pipe.to('cuda'), 'cuda'


def tiny_pipe():
    """random-weight CogVideoXImageToVideoPipeline (real class and call path; tiny configs after diffusers' own pipeline tests)"""
    import torch
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXImageToVideoPipeline, CogVideoXTransformer3DModel
    torch.manual_seed(0)
    tf = CogVideoXTransformer3DModel(num_attention_heads=4, attention_head_dim=16, in_channels=8, out_channels=4, time_embed_dim=2,
                                     text_embed_dim=32, num_layers=1, sample_width=4, sample_height=4, sample_frames=9, patch_size=2,
                                     temporal_compression_ratio=4, max_text_seq_length=16, use_rotary_positional_embeddings=True,
                                     use_learned_positional_embeddings=True)
    vae = AutoencoderKLCogVideoX(in_channels=3, out_channels=3,
                                 down_block_types=('CogVideoXDownBlock3D',) * 4, up_block_types=('CogVideoXUpBlock3D',) * 4,
                                 block_out_channels=(8, 8, 8, 8), latent_channels=4, layers_per_block=1, norm_num_groups=2,
                                 temporal_compression_ratio=4)
    sch = CogVideoXDDIMScheduler.from_pretrained(MODEL_ID, subfolder='scheduler', revision=REVISION)
    return CogVideoXImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=tf, scheduler=sch)


def generate(pipe, dev, spec, od, limit_s, dry):
    import torch
    t1 = time.time()
    cam, idx, real = L.EC.real_frames(spec)
    assert idx[-1] == spec['look_end']
    N, ri, h, w, steps = N_FRAMES, spec['readout_model_frame'], H, W, STEPS
    if dry == 'tiny':
        N, h, w, steps = 9, 32, 32, 2; ri = min(ri, N - 1)
    image = Image.fromarray(real[-1]).resize((w, h), Image.BICUBIC)
    kw = dict(image=image, prompt=spec['prompt'], num_videos_per_prompt=1, num_inference_steps=steps, num_frames=N, guidance_scale=GUIDANCE,
              height=h, width=w, generator=torch.Generator(device=dev).manual_seed(spec['seed']), output_type='np')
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
        from diffusers import CogVideoXImageToVideoPipeline
        bad = L.check_call(CogVideoXImageToVideoPipeline.__call__, kw)
        assert not bad, ('unknown call arguments', bad)
    frames = pipe(**kw).frames[0]
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    assert frames.shape[0] == N and frames.shape[1:3] == (h, w), frames.shape
    L.save_clip(frames, od, FPS, ri, lambda f: np.array(Image.fromarray(f).resize((640, 480), Image.BICUBIC)))
    sec = time.time() - t1
    (od / 'meta.json').write_text(json.dumps(dict(spec, camera=cam, look_frames_used=[idx[-1]], n_look_frames=1, model_fps=FPS, n_frames=N,
                                                  fps_real=L.FPS_REAL, height=h, width=w, steps=steps, guidance_scale=GUIDANCE,
                                                  negative_prompt=None, readout_model_frame=int(ri),
                                                  readout_real_frame_nominal=spec['look_end'] + ri * L.FPS_REAL / FPS,
                                                  model=MODEL_ID, revision=REVISION, dry=dry or False, clip_seconds=sec), indent=1))
    (od / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def standin_frames(spec, kw):
    cam = L.EC.real_frames(spec)[0]
    fr, _ = L.real_at(spec, cam, kw['num_frames'], 0, FPS)
    return np.stack([np.asarray(Image.fromarray(f).resize((kw['width'], kw['height']), Image.BICUBIC)) for f in fr]).astype(np.float32) / 255.0


if __name__ == '__main__':
    L.main(__import__(__name__))
