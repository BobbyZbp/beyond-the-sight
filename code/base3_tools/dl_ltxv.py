"""Card BL2 (B): download Lightricks/LTX-Video-0.9.5 (ungated, OpenRAIL-M licence file in the repo) to $B/cache/hf, diffusers
subfolders only (no media/). token=False; refuses a gated repo. Verifies every safetensors shard opens and its last tensor reads.
    python dl_ltxv.py"""
import os, sys, time
assert not os.environ.get('HF_TOKEN') and not os.environ.get('HUGGING_FACE_HUB_TOKEN') and not os.environ.get('HF_TOKEN_PATH')
from huggingface_hub import snapshot_download, model_info
RID, REV = 'Lightricks/LTX-Video-0.9.5', 'e58e28c39631af4d1468ee57a853764e11c1d37e'
PAT = ['model_index.json', '*.license.txt', 'README.md', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'transformer/*', 'vae/*']
mi = model_info(RID, revision=REV, token=False, files_metadata=True)
assert not mi.gated, ('gated', RID, mi.gated)
import fnmatch
sz = sum(s.size or 0 for s in mi.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in PAT))
print('to download %.2f GB' % (sz / 1e9), flush=True)
t0 = time.time()
p = snapshot_download(RID, revision=REV, token=False, allow_patterns=PAT, max_workers=4)
print('done', RID, REV, p, '%.0f s' % (time.time() - t0), flush=True)
from safetensors import safe_open
n = 0
for d in ('text_encoder', 'transformer', 'vae'):
    for f in sorted(os.listdir(os.path.join(p, d))):
        if f.endswith('.safetensors'):
            with safe_open(os.path.join(p, d, f), 'pt') as h:
                k = list(h.keys())[-1]; h.get_tensor(k); n += 1
print('verified shards', n, flush=True)
