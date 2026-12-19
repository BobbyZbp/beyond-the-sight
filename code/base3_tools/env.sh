# card BL1: login-node environment for the base3 CPU tests (caches on scratch; no token; offline)
B=/pscratch/sd/b/bobby/rfr_b; OO=$B/oov2
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH
export HF_HOME=$B/cache/hf HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$B/cache TORCH_HOME=$B/cache/torch MPLCONFIGDIR=$B/cache/mpl PYTHONUNBUFFERED=1
export PYTHONPATH=$B/deps/code/released-from-rest/src TMPDIR=$B/tmp OMP_NUM_THREADS=8
PY=$B/env/video/bin/python
