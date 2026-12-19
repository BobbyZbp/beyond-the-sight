"""Card BL2 (B): CPU check of the REAL LTXV pipeline as a job loads it (offline cache, no token): module import order (protobuf path),
LTXConditionPipeline.from_pretrained at the pinned revision in bf16, the real T5 tokenizer on the base prompt, encode_prompt shapes,
the VAE / transformer factors the frame mapping assumes (temporal 8, spatial 32), and the condition trimming rule.
    python ltxv_load_check.py      (env: base3_tools/env.sh, OMP_NUM_THREADS=2)"""
import os
import resource
import sys
import time

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import base3_ltxv as M  # noqa: E402  (puts deps/cog_protobuf first)
import torch  # noqa: E402
from diffusers import LTXConditionPipeline  # noqa: E402

t0 = time.time()
pipe = LTXConditionPipeline.from_pretrained(M.MODEL_ID, torch_dtype=torch.bfloat16, revision=M.REVISION)
print('loaded %.0f s' % (time.time() - t0), type(pipe.tokenizer).__name__, flush=True)
ids = pipe.tokenizer(M.L.PROMPT).input_ids
print('tokens', len(ids), ids[-3:])
with torch.no_grad():
    pe, pm, ne, nm = pipe.encode_prompt(M.L.PROMPT, M.NEG, do_classifier_free_guidance=True, device='cpu')
print('prompt_embeds', tuple(pe.shape), 'mask sum', int(pm.sum()), 'neg', tuple(ne.shape))
print('vae temporal', pipe.vae_temporal_compression_ratio, 'spatial', pipe.vae_spatial_compression_ratio, 'timestep_conditioning',
      pipe.vae.config.timestep_conditioning, 'transformer patch', pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size)
assert pipe.vae_temporal_compression_ratio == 8 and pipe.vae_spatial_compression_ratio == 32
assert pipe.trim_conditioning_sequence(0, 5, 41) == 1 and pipe.trim_conditioning_sequence(0, 3, 41) == 1   # why one image condition per look frame
assert M.H % 32 == 0 and M.W % 32 == 0
print('peak RSS %.1f GB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), 'PASS', flush=True)
