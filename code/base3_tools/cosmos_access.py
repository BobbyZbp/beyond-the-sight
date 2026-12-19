"""Card BL2 step 1: read-only access check with the owner's existing HF login.
Never reads/prints the token; never calls any accept/agree endpoint. Only model_info + one small file download.
    python cosmos_access.py <repo_id> [<small_file> ...]
Env: HF_TOKEN_PATH=~/.cache/huggingface/token (default path), HF_TOKEN / HUGGING_FACE_HUB_TOKEN unset, HF_HOME on scratch."""
import os, sys, json
assert not os.environ.get('HF_TOKEN') and not os.environ.get('HUGGING_FACE_HUB_TOKEN')
from huggingface_hub import model_info, hf_hub_download
rid = sys.argv[1]
files = sys.argv[2:]
out = {'repo': rid}
try:
    mi = model_info(rid, files_metadata=True)
    out['gated'] = mi.gated
    out['sha'] = mi.sha
    out['license'] = (mi.card_data or {}).get('license') if mi.card_data else None
    sib = [(s.rfilename, s.size or 0) for s in (mi.siblings or [])]
    out['n_files'] = len(sib)
    out['total_GB'] = round(sum(z for _, z in sib) / 1e9, 2)
    out['top_dirs'] = {}
    for f, z in sib:
        d = f.split('/')[0] if '/' in f else '.'
        out['top_dirs'][d] = round(out['top_dirs'].get(d, 0) + z / 1e9, 3)
    out['small_files'] = [f for f, z in sib if f.endswith('.json') and z < 200000][:40]
except Exception as e:
    out['model_info_error'] = '%s: %s' % (type(e).__name__, str(e).splitlines()[0][:200])
for f in files:
    try:
        p = hf_hub_download(rid, f, revision=out.get('sha'))
        out.setdefault('download_ok', []).append(f)
    except Exception as e:
        out.setdefault('download_err', {})[f] = '%s: %s' % (type(e).__name__, str(e).splitlines()[0][:200])
print(json.dumps(out, indent=1))
