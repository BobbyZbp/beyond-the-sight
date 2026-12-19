"""Card BL1: public, ungated weights only. Run with HF_TOKEN / HUGGING_FACE_HUB_TOKEN unset; token=False is passed as well.
    python dl.py <repo_id> <revision>      (cache: HF_HOME=$B/cache/hf)"""
import os, sys, time
assert not os.environ.get('HF_TOKEN') and not os.environ.get('HUGGING_FACE_HUB_TOKEN') and not os.environ.get('HF_TOKEN_PATH')
from huggingface_hub import snapshot_download, model_info
rid, rev = sys.argv[1], sys.argv[2]
mi = model_info(rid, revision=rev, token=False)
assert not mi.gated, ('gated', rid, mi.gated)
t0 = time.time()
p = snapshot_download(rid, revision=rev, token=False, max_workers=8)
print('done', rid, rev, p, '%.0f s' % (time.time() - t0), flush=True)
