"""Card BL2: CPU check that the CogVideoX-5B-I2V tokenizer loads the way the GPU worker loads it (module import order of the worker,
pipeline cache path, offline) and gives the same ids for the row prompt as the raw sentencepiece model (+ EOS id 1).
    cd oov2/code; python base3_tools/cog_tok_check.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import base3_cogvx5bi2v as M  # noqa: E402  (same import order as the worker: the row module first)
L = M.L

from huggingface_hub import snapshot_download  # noqa: E402
from transformers import T5Tokenizer  # noqa: E402
import sentencepiece as spm  # noqa: E402
import google.protobuf as pb  # noqa: E402

d = snapshot_download(M.MODEL_ID, revision=M.REVISION, allow_patterns=['tokenizer/*', 'model_index.json'])
tok = T5Tokenizer.from_pretrained(d, subfolder='tokenizer')
sp = spm.SentencePieceProcessor(model_file=os.path.join(d, 'tokenizer', 'spiece.model'))
a = tok(L.PROMPT, add_special_tokens=True).input_ids
b = sp.encode(L.PROMPT) + [1]
# the pipeline's own call: padding to max_sequence_length 226, truncation
c = tok([L.PROMPT], padding='max_length', max_length=226, truncation=True, add_special_tokens=True, return_tensors='pt').input_ids[0].tolist()
print('protobuf', pb.__version__, pb.__file__)
print('tokenizer', type(tok).__name__, 'len', len(tok), 'prompt ids', len(a))
ok = a == b and c[:len(b)] == b and set(c[len(b):]) <= {0} and len(c) == 226
print('PASS tok: ids == sentencepiece + EOS; padded call ok' if ok else 'FAIL tok: %s vs %s' % (a[:20], b[:20]))
sys.exit(0 if ok else 1)
