# ovf_curve.py — copy of e3_curve.py for the "Does it overfit?" tests (overfit/STEP1_DESIGN.md), session B 2026-12-12.
# Identical to e3_curve.py except: (1) optional unit field "edit" ('mirror' | 'static', T5): mirror = context frames flipped
# left-right, generated camera region flipped back before saving; static = every context frame replaced by the first one;
# (2) units with an "edit" field write to <out>_<row>. Units without "edit" behave exactly as in e3_curve.py.
# e3_curve.py itself is not changed (frozen pipeline; TEST gate hashes).
# sys_probe_curve.py — fork of ovf_curve.py for card D (base2 rows: prompt-pushed VACE P1-P3 and causal probes; decision.md C5),
# 2026-12-11. Differences from ovf_curve.py (units without these fields behave exactly as in ovf_curve.py):
#  (1) edit 'reverse' = context (look) frames in reversed time order; edit 'noball' = the ball's pixels in each context frame
#      (DAM4SAM mask of camera A, dilated 7 px) filled from the same pixels of the earliest frame of the same recording and camera
#      whose dilated ball mask does not overlap that region, else mid-grey (128); context frames WITHOUT a segmentation file are
#      left unedited (the raw data has masks only from about t_turn-6 on) and are counted in meta.noball; 'static' (FREEZE) kept;
#  (2) units whose "row" starts with "B2_" write to <out>_<row> (P1, P2, P3 share point, scene and seed 0);
#  (3) every clip's meta.json carries "context_check": edited vs unedited model input (video and mask arrays before the pipe
#      call): per-frame max abs difference over context frames and over generated frames (must be 0), mask equality;
#      SYS_PROBE_DUMP=1 also saves both inputs' context frames to context_input.npz (smoke / dry only);
#  (4) requeue takes --queues (default prompt,probe).
"""VIDEO-K on the curve (FINAL PROMPT B2 "VIDEO-K", A3b). Wan2.1-VACE-1.3B temporal extension of camera A's real video, the E3
code path: the pipeline, prompt, negative prompt, 832x480 canvas and keep-21 rule are imported from
released-from-rest/results/render_test/e3/e3_vace_continue.py (unchanged); the call below passes the same arguments as its main().

Per clip (one unit = point, scene, seed): t_turn, look end and t_return from the curve run's seen file of that point; camera A
real frames up to the look end, resampled from real 15 fps to the model's 16 fps (the last <= 21 model frames kept); the clip's
frame count from ITS OWN gap (look end -> t_return), rounded up to 4k+1; the read-out frame = the model frame nearest t_return.

    python e3_curve.py units --point P --seeds 0,1,2,3 --queue DIR [--every-second]      (login node: writes unit files)
    python e3_curve.py worker --root RUN --out OUT --tag JOB_HOST_GPU [--dry] [--deadline EPOCH] [--smoke-spc S]
    python e3_curve.py requeue --root RUN                                                (job start: stale claims back to todo)
    python e3_curve.py vae --out DIR [--dry] [--quick]                                   (G0c: real t_return frames through the VAE)
    python e3_curve.py read --point P --out OUT                                          (CPU: read-out -> oov2/T3/video_p<P>.json)
Queues: RUN/queue/{main,filler}/{todo,claimed/<tag>,done}; a unit is claimed by os.rename (atomic on one file system).
"""
import argparse, gc, json, os, sys, time, traceback, socket, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

E3 = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3'
sys.path.insert(0, E3)
sys.path.insert(1, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src')
import e3_vace_continue as E  # noqa: E402  (MODEL_ID, PROMPT, NEG, FPS_MODEL, KEEP, RAW, build, tiny_pipe)

RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
LOOK = {0: 3, 2: 5, 8: 11}
FPS_REAL = 15.0


def seen_items(point):
    cset = json.load(open(RC + '/curve_set_candidate.json'))['sequences']
    out = {}
    for i in range(16):
        run = RC + '/run_p%d_piece%02d' % (point, i)
        for it in json.load(open(run + '/seen/index.json'))['items']:
            if it['L'] == LOOK[point] and it['scene'] in cset:
                out[it['scene']] = run + '/seen/' + it['file']
    assert set(out) == set(cset)
    return out


def clip_spec(point, scene):
    z = np.load(seen_items(point)[scene])
    look_end, t_ret = int(z['frames'][-1]), int(z['t_return_frame'])
    t_turn = int(z['frames'][len(z['frames']) - 1 - point])
    gap = t_ret - look_end
    n = E.KEEP + int(np.ceil(gap * E.FPS_MODEL / FPS_REAL))
    n += (-(n - 1)) % 4
    return dict(point=point, scene=scene, t_turn=t_turn, look_end=look_end, t_return=t_ret, gap=gap, n_frames=n)


def cmd_units(a):
    q = Path(a.queue) / 'todo'; q.mkdir(parents=True, exist_ok=True)
    scenes = sorted(seen_items(a.point))
    if a.every_second:
        scenes = scenes[::2]
    if a.every_fourth:                                   # CORRECTION 3: VACE-14B on every fourth of the sorted 126 (32 recordings)
        scenes = scenes[::4]
    n = 0
    G = gates(a.point, len(a.seeds.split(','))) if a.gate == 'belief' else None
    for seed in [int(x) for x in a.seeds.split(',')]:
        for s in scenes:
            u = dict(clip_spec(a.point, s), seed=seed, model=a.model)
            if G is not None:                              # METHOD_RULES M3 (GVID): pins FIXED in this seed
                u.update(row='GVID', gate=dict(rule='METHOD_RULES M3', fixed=G[s]['fixed'][seed], free=G[s]['free'][seed],
                                               g=G[s]['g'], dilate_px=4))
            name = '%sp%d_s%d_%s.json' % ('' if a.model == '1.3B' else 'w14b_', a.point, seed, s.split('/')[-1])
            if G is not None:
                name = 'gvid_' + name
            # file names sort the queue: the point order is given by the prefix written by the caller (--order)
            (q / ('%02d_%s' % (a.order, name))).write_text(json.dumps(u))
            n += 1
    print('units', n, 'in', q)


def gates(point, n_seeds):
    """METHOD_RULES M3: g_k = cross-fitted p*_k (EGB, A0 features); seed s leaves pin k free iff (s + v_rk) / n_seeds < g_k,
    v_rk ~ U(0, 1) from default_rng([crc32(scene), k]). Returns scene -> fixed / free object ids per seed, and g."""
    import zlib
    F = json.load(open(OO + '/T2/egb/features_A0_p%d.json' % point))
    out = {}
    for r in F['rows']:
        s, k = r['scene'], int(r['object'])
        e = out.setdefault(s, dict(fixed={x: [] for x in range(n_seeds)}, free={x: [] for x in range(n_seeds)}, g={}))
        v = float(np.random.default_rng([zlib.crc32(s.encode()), k]).uniform())
        e['g'][str(k)] = float(r['p_star'])
        for x in range(n_seeds):
            (e['free'] if (x + v) / n_seeds < r['p_star'] else e['fixed'])[x].append(k)
    return out


def gate_masks(spec, cam, H, W, x0):
    """FIXED pins' camera-A masks at the last look frame, dilated; returns (pixel mask in model frame coords, last look rgb, counts)"""
    from scipy.ndimage import binary_dilation
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    seq = g.Seq(spec['scene'])                                  # refuses anything outside TRAIN
    C = sm.Cam(seq, cam, spec['look_end'])
    fx = np.zeros(C.ids.shape, bool); n_fixed_drawn, n_fixed_hidden = 0, 0
    for k in spec['gate']['fixed']:
        m = C.ids == k
        if m.sum() == 0:
            n_fixed_hidden += 1                                 # no mask at the last look frame: left free (rule M3)
            continue
        fx |= binary_dilation(m, iterations=spec['gate']['dilate_px']); n_fixed_drawn += 1
    if W < 640:                                                 # dry test resolution
        fx = np.array(Image.fromarray(fx.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
        full = np.zeros((H, W), bool); full[:, :] = fx[:H]
    else:
        full = np.zeros((H, W), bool); full[:, x0:x0 + fx.shape[1]] = fx[:H]
    return full, n_fixed_drawn, n_fixed_hidden


def real_frames(spec):
    from rfr.gen3c_bridge import gs_cache as g
    seq = g.Seq(spec['scene'])                                  # refuses anything outside TRAIN
    cam = sorted(seq.cam_ids)[0]
    d = E.RAW / spec['scene'].split('/')[0] / spec['scene'].split('/')[-1] / cam / 'rgb'
    ks = np.arange(E.KEEP)[::-1]
    idx = [int(round(spec['look_end'] - k * FPS_REAL / E.FPS_MODEL)) for k in ks]
    idx = [i for i in idx if i >= 0]
    return cam, idx, [np.array(Image.open(d / ('%05d.jpg' % i)))[..., :3] for i in idx]


MODELS = {'1.3B': E.MODEL_ID, '14B': 'Wan-AI/Wan2.1-VACE-14B-diffusers'}   # 14B: robustness row only (CORRECTION 3)
LIMIT_14B = 20 * 60          # CORRECTION 3: stop 14B if one clip takes more than 20 min


def load_pipe(dry, model='1.3B', lora=None):
    import torch
    if dry:
        return E.tiny_pipe(), 'cpu'
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    mid = MODELS[model]
    vae = AutoencoderKLWan.from_pretrained(mid, subfolder='vae', torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(mid, vae=vae, torch_dtype=torch.bfloat16)
    if lora:                                     # session B, method d (methods/d_lora.md): LoRA adapter merged into the transformer
        from peft import PeftModel
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora).merge_and_unload()   # no dtype cast: keeps diffusers fp32 modules
    return pipe.to('cuda'), 'cuda'


class ClipTimeout(Exception):
    pass


NOBALL_DILATE = 7
GREY = 128


ROLES = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/roles_train.jsonl'


def ball_ids(scene):
    """the ball = the registered mover of roles_train.jsonl (the converter's 'type' is wrong for a few scenes, e.g. scene_00061:
    mover 5 typed 'pin'); colour key from the converted meta."""
    movers = {r['mover'] for r in map(json.loads, open(ROLES)) if r['scene_id'] == scene}
    meta = json.load(open('/pscratch/sd/b/bobby/rfr_b/data/gs_physics/converted/%s.json' % scene))
    return [(int(o['id']), o['colour_key']) for o in meta['objects'] if int(o['id']) in movers]


def ball_masks(scene, cam):
    """{frame: ball mask (480x640 bool, undilated)} for every frame of camera `cam` that has a DAM4SAM segmentation file.
    Colour rule as gs_cache.View: |seg - round(colour_key*255)| summed over RGB <= 3. Exactly one ball per recording required."""
    b = ball_ids(scene)
    if len(b) != 1:
        raise ValueError('%s: %d registered movers' % (scene, len(b)))
    col = np.round(np.array([float(x) for x in b[0][1].split('_')]) * 255).astype(int)
    d = E.RAW / scene.split('/')[0] / scene.split('/')[-1] / cam / 'filtered_segmentation_DAM4SAM'
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith('.png'):
            segc = np.array(Image.open(d / f))[..., :3].astype(int)
            out[int(f[:5])] = np.abs(segc - col).sum(-1) <= 3
    return out


def noball_fill(spec, cam, idx, real):
    """card D NOBALL: per context frame with a mask, region R = ball mask dilated NOBALL_DILATE px; filled from the same pixels of
    the earliest segmented frame g of the same recording and camera with (dilated ball mask of g) & R empty, else GREY."""
    from scipy.ndimage import binary_dilation
    st = np.ones((3, 3), bool)
    M = ball_masks(spec['scene'], cam)
    D = {f: binary_dilation(m, structure=st, iterations=NOBALL_DILATE) if m.any() else m for f, m in M.items()}
    rgb_dir = E.RAW / spec['scene'].split('/')[0] / spec['scene'].split('/')[-1] / cam / 'rgb'
    out, log = [], []
    for f, im in zip(idx, real):
        if f not in M:
            out.append(im.copy()); log.append(dict(frame=int(f), fill='no_mask', pixels=0)); continue
        R = D[f]
        if not R.any():
            out.append(im.copy()); log.append(dict(frame=int(f), fill='ball_not_in_view', pixels=0)); continue
        src = next((g for g in sorted(M) if not (D[g] & R).any()), None)
        x = im.copy()
        if src is None:
            x[R] = GREY; log.append(dict(frame=int(f), fill='grey', pixels=int(R.sum())))
        else:
            s_im = np.array(Image.open(rgb_dir / ('%05d.jpg' % src)))[..., :3]
            x[R] = s_im[R]
            log.append(dict(frame=int(f), fill='frame', source=int(src), source_after_look_end=bool(src > spec['look_end']),
                            pixels=int(R.sum())))
        out.append(x)
    fills = [l['fill'] for l in log]
    summary = dict(ball_id=ball_ids(spec['scene'])[0][0], ball_from='roles_train.jsonl mover', dilate_px=NOBALL_DILATE, n_context=len(log), n_no_mask=fills.count('no_mask'), n_frame=fills.count('frame'),
                   n_grey=fills.count('grey'), n_ball_not_in_view=fills.count('ball_not_in_view'),
                   n_source_after_look_end=sum(bool(l.get('source_after_look_end')) for l in log),
                   fill=('grey' if fills.count('grey') and not fills.count('frame') else 'frame' if fills.count('frame') and not fills.count('grey')
                         else 'mixed' if fills.count('grey') else 'none'), frames=log)
    return out, summary


def generate_clip(pipe, dev, spec, seed, out_dir, dry, limit_s=0, model='1.3B'):
    """one clip; writes clip.mp4, readout_frame.png, meta.json, FINISHED. Returns seconds. limit_s > 0: abort (ClipTimeout) when a
    denoising step ends after limit_s seconds."""
    import torch
    t1 = time.time()
    cam, idx, real = real_frames(spec)
    real_orig = [f.copy() for f in real]
    edit = spec.get('edit'); noball_log = None
    if edit == 'mirror':
        real = [np.ascontiguousarray(f[:, ::-1]) for f in real]
    elif edit == 'static':
        real = [real[0].copy() for _ in real]
    elif edit == 'reverse':
        real = [f.copy() for f in real[::-1]]
    elif edit == 'noball':
        real, noball_log = noball_fill(spec, cam, idx, real)
    elif edit is not None:
        raise ValueError('unknown edit %r' % edit)
    ret_model = len(real) - 1 + int(round(spec['gap'] * E.FPS_MODEL / FPS_REAL))
    if dry:
        H, W, steps, N = 96, 160, 2, 17
        real = real[-5:]; real_orig = real_orig[-5:]; ret_model = min(len(real) - 1 + 6, N - 1)
    else:
        H, W, steps, N = 480, 832, 30, spec['n_frames']
    vid, msk, x0 = E.build(real, N, H, W)
    vid0, msk0, _ = E.build(real_orig, N, H, W)               # unedited input, for the context check only
    va, va0 = np.stack([np.asarray(v) for v in vid]).astype(int), np.stack([np.asarray(v) for v in vid0]).astype(int)
    nk_ = len(real); dif = np.abs(va - va0).reshape(N, -1).max(1)
    context_check = dict(n_context=nk_, max_diff_context=[int(x) for x in dif[:nk_]], max_diff_generated=int(dif[nk_:].max()) if N > nk_ else 0,
                         mask_equal=bool(all(np.array_equal(np.asarray(m), np.asarray(m0)) for m, m0 in zip(msk, msk0))))
    if os.environ.get('SYS_PROBE_DUMP') == '1':
        np.savez_compressed(out_dir / 'context_input.npz', edited=va[:nk_].astype(np.uint8), unedited=va0[:nk_].astype(np.uint8))
    del va, va0, vid0, msk0
    gate_log = None
    if spec.get('gate'):                                        # METHOD_RULES M3: keep FIXED pins at the last look frame's pixels
        full, nd, nh = gate_masks(spec, cam, H, W, x0)
        last = np.array(vid[len(real) - 1]); nk = len(real)
        for i in range(nk, N):
            v_ = np.array(vid[i]); m_ = np.array(msk[i])
            v_[full] = last[full]; m_[full] = 0
            vid[i] = Image.fromarray(v_); msk[i] = Image.fromarray(m_)
        gate_log = dict(fixed=spec['gate']['fixed'], free=spec['gate']['free'], fixed_drawn=nd, fixed_without_mask=nh,
                        fixed_pixels=int(full.sum()))
        Image.fromarray((full * 255).astype(np.uint8)).save(out_dir / 'gate_mask.png')
    kw = dict(video=vid, mask=msk, height=H, width=W, num_frames=N, num_inference_steps=steps, guidance_scale=5.0,
              generator=torch.Generator(device=dev).manual_seed(seed), output_type='np')
    if dry:
        g_ = torch.Generator().manual_seed(0)
        kw.update(prompt_embeds=torch.randn(1, 16, 32, generator=g_), negative_prompt_embeds=torch.randn(1, 16, 32, generator=g_))
    else:
        kw.update(prompt=spec.get('prompt', E.PROMPT), negative_prompt=E.NEG)     # session B: optional per-unit prompt (cube_stacks A2)
    if limit_s:
        def _cb(p_, i_, t_, ck):
            if time.time() - t1 > limit_s:
                raise ClipTimeout('clip passed %d s at step %d' % (limit_s, i_))
            return ck
        kw.update(callback_on_step_end=_cb)
    frames = pipe(**kw).frames[0]
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    if edit == 'mirror':                                         # flip the camera region back (side bands are grey padding)
        cw = 640 if W >= 640 else W
        frames = frames.copy(); frames[:, :, x0:x0 + cw] = frames[:, :, x0:x0 + cw][:, :, ::-1]
    import imageio
    w_ = imageio.get_writer(str(out_dir / 'clip.mp4'), fps=E.FPS_MODEL); [w_.append_data(f) for f in frames]; w_.close()
    ri = min(ret_model, N - 1)
    rf = frames[ri][:, x0:x0 + 640] if W >= 640 else np.array(Image.fromarray(frames[ri]).resize((640, 480)))
    Image.fromarray(rf).save(out_dir / 'readout_frame.png')
    sec = time.time() - t1
    (out_dir / 'meta.json').write_text(json.dumps(dict(spec, seed=seed, camera=cam, real_frames_used=idx, readout_model_frame=int(ri),
                                                       n_frames=N, fps_real=FPS_REAL, height=H, width=W, steps=steps, prompt=spec.get('prompt', E.PROMPT),
                                                       dry=dry, model=MODELS.get(model, E.MODEL_ID), clip_seconds=sec, gate=gate_log,
                                                       context_check=context_check, noball=noball_log), indent=1))
    (out_dir / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def claim(root, qname, tag, fits=None):
    """first unit in file-name order (that fits, if a predicate is given), taken by atomic rename"""
    todo = Path(root) / 'queue' / qname / 'todo'
    cl = Path(root) / 'queue' / qname / 'claimed' / tag; cl.mkdir(parents=True, exist_ok=True)
    for f in sorted(os.listdir(todo)) if todo.exists() else []:
        if fits is not None:
            try:
                if not fits(json.loads((todo / f).read_text())):
                    continue
            except (FileNotFoundError, ValueError):
                continue
        try:
            os.rename(todo / f, cl / f)
            return cl / f
        except (FileNotFoundError, OSError):
            continue
    return None


def node_lock(job):
    """one model load at a time per node (CPU RAM): mkdir lock in /tmp, stale after 20 min"""
    lk = '/tmp/oov2_modelload_%s' % job
    t0 = time.time()
    while True:
        try:
            os.mkdir(lk); return lk
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lk) > 1200:
                    os.rmdir(lk); continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > 3600:
                return None
            time.sleep(5)


def cmd_worker(a):
    import torch
    root, out = Path(a.root), Path(a.out)
    log = root / 'logs' / ('worker_%s.jsonl' % a.tag); log.parent.mkdir(parents=True, exist_ok=True)
    job = a.tag.split('_')[0]
    def wlog(**kw):
        with open(log, 'a') as f:
            f.write(json.dumps(kw) + '\n')
    def load(model, lora=None):
        lk = node_lock(job) if model != '1.3B' else None
        t0 = time.time()
        try:
            pipe, dev = load_pipe(a.dry, model, lora)
        finally:
            if lk:
                os.rmdir(lk)
        if dev == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        wlog(event='loaded', model=model, lora=lora, seconds=time.time() - t0, host=socket.gethostname(), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'))
        return pipe, dev, time.time() - t0
    cur = '1.3B'; cur_lora = None
    pipe, dev, load_s = load(cur)
    mem = lambda: (torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0.0
    # MASTER PLAN §4: 1.3B runs on 40 GB or 80 GB GPUs; 14B units and units tagged hbm80g_only only on 80 GB GPUs
    gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if dev == 'cuda' else float(os.environ.get('OOV2_FAKE_GPU_GIB', 80))
    big = gib > 70
    wlog(event='gpu', total_gib=round(gib, 1), big=big)
    spf = {'1.3B': a.smoke_spc or 1.7, '14B': 30.0}     # s per model frame; 14B prior (conservative) until its first clip is timed
    times, n = [], 0
    def fits(u):
        m = u.get('model', '1.3B')
        if (m == '14B' or u.get('hbm80g_only')) and not big:
            return False
        if m == '14B' and (root / 'STOP14B').exists():
            return True                                   # claimed only to be moved aside (below)
        est = spf[m] * u['n_frames'] * 1.2 + (240 if m != cur else 0)
        return not a.hard_end or time.time() + est < a.hard_end
    while True:
        if (root / 'STOP').exists() or (root / 'SLOW').exists():
            break
        if a.deadline and time.time() > a.deadline:
            break
        u = None
        for qn in a.queues.split(','):                                  # queue order (gated queue: METHOD_RULES M3; old workers read main only)
            u = claim(root, qn, a.tag, fits)                            # first unit (file-name order) whose estimate ends before hard_end
            if u is not None:
                break
        if u is None and a.cpu_flag and os.path.exists(a.cpu_flag):          # filler only while a CPU task on THIS node runs
            u = claim(root, 'filler', a.tag, fits)
        if u is None:
            break
        spec = json.loads(u.read_text())
        model = spec.get('model', '1.3B')
        if model == '14B' and (root / 'STOP14B').exists():
            sk = u.parent.parent.parent / 'skipped14b'; sk.mkdir(exist_ok=True); os.rename(u, sk / u.name)
            wlog(event='skip14b', unit=u.name); continue
        if model != cur or spec.get('lora') != cur_lora:
            del pipe; gc.collect()
            if dev == 'cuda':
                torch.cuda.empty_cache()
            pipe, dev, _ = load(model, spec.get('lora')); cur = model; cur_lora = spec.get('lora')
        base = out if model == '1.3B' else Path(str(out) + '14b')
        if spec.get('lora'):
            base = Path(str(out) + '_' + spec['row'])
        if spec.get('row') == 'GVID':
            base = Path(str(out) + '_gvid')
        if spec.get('edit'):
            base = Path(str(out) + '_' + spec['row'])
        if str(spec.get('row', '')).startswith('B2_'):              # card D: every base2 row in its own tree
            base = Path(str(out) + '_' + spec['row'])
        od = base / ('p%d' % spec['point']) / spec['scene'].replace('/', '__') / ('seed%d' % spec['seed']); od.mkdir(parents=True, exist_ok=True)
        rec = dict(event='clip', unit=u.name, tag=a.tag, model=model)
        if (od / 'FINISHED').exists():
            rec.update(skipped=True)
        else:
            try:
                if a.dry and os.environ.get('OOV2_FAKE_OOM') == u.name:      # login-node test hook only (--dry)
                    raise torch.cuda.OutOfMemoryError('fake OOM for the dry test')
                sec = generate_clip(pipe, dev, spec, spec['seed'], od, a.dry, limit_s=LIMIT_14B if model == '14B' else 0, model=model)
                rec.update(seconds=sec, n_frames=spec['n_frames'], peak_gib=mem())
                if model == '1.3B':
                    times.append(sec / spec['n_frames'])
                else:
                    spf['14B'] = sec / spec['n_frames']
                    if sec > LIMIT_14B:
                        (root / 'STOP14B').write_text('%s: 14B clip %s took %.0f s > %d s\n' % (a.tag, u.name, sec, LIMIT_14B))
            except torch.cuda.OutOfMemoryError:
                if not big:                           # 40 GB GPU: put the unit back, tagged for 80 GB GPUs only (MASTER PLAN §4)
                    gc.collect(); torch.cuda.empty_cache()
                    spec['hbm80g_only'] = True
                    tmp = u.parent / (u.name + '.tag'); tmp.write_text(json.dumps(spec)); os.rename(tmp, u)
                    os.rename(u, u.parent.parent.parent / 'todo' / u.name)
                    wlog(event='oom_requeue_hbm80g_only', unit=u.name, gib=round(gib, 1)); continue
                (od / 'FAILED').write_text(traceback.format_exc()); rec.update(failed=True, oom=True)
            except ClipTimeout as e:
                (od / 'FAILED').write_text('timeout: %s\n' % e); rec.update(failed=True, timeout=True)
                (root / 'STOP14B').write_text('%s: 14B clip %s passed %d s (%s)\n' % (a.tag, u.name, LIMIT_14B, e))
            except Exception:
                (od / 'FAILED').write_text(traceback.format_exc()); rec.update(failed=True)
        done = u.parent.parent.parent / 'done'; done.mkdir(exist_ok=True)
        os.rename(u, done / u.name)
        wlog(**rec)
        n += 1
        if len(times) == 3 and a.smoke_spc and np.mean(times) > 2 * a.smoke_spc:      # A3b-8, per model frame (1.3B clips only)
            (root / 'SLOW').write_text('%s: %.2f s per model frame over the first 3 clips, smoke %.2f\n' % (a.tag, np.mean(times), a.smoke_spc))
            break
    wlog(event='exit', clips=n, mean_seconds_per_frame_13b=float(np.mean(times)) if times else None, peak_gib=mem(), model=cur)


def cmd_requeue(a):
    root = Path(a.root)
    live = subprocess.run(['squeue', '--me', '-h', '-o', '%i'], capture_output=True, text=True).stdout.split()
    n = 0
    for qn in a.queues.split(','):
        cl = root / 'queue' / qn / 'claimed'
        if not cl.exists():
            continue
        for tagdir in cl.iterdir():
            if tagdir.name.split('_')[0] in live:
                continue
            for f in tagdir.iterdir():
                os.rename(f, root / 'queue' / qn / 'todo' / f.name); n += 1
    print('requeued', n)


def cmd_vae(a):
    """G0c: each real camera-A t_return frame (the 126) placed on the 832x480 canvas as a one-frame video, encoded and decoded
    once by the VACE VAE (float32), the centre 640x480 crop saved; read out later on CPU."""
    import torch
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.dry:
        from diffusers import AutoencoderKLWan
        vae = E.tiny_pipe().vae; dev = 'cpu'
    else:
        from diffusers import AutoencoderKLWan
        vae = AutoencoderKLWan.from_pretrained(E.MODEL_ID, subfolder='vae', torch_dtype=torch.float32).to('cuda'); dev = 'cuda'
    t0 = time.time()
    for s in sorted(rr)[:3] if a.quick else sorted(rr):
        f = rr[s]
        img = np.array(Image.open(E.RAW / s.split('/')[0] / s.split('/')[-1] / f['camera'] / 'rgb' / ('%05d.jpg' % f['t_return'])))[..., :3]
        H, W = (96, 160) if a.dry else (480, 832)
        vid, _, x0 = E.build([img], 1, H, W)
        x = torch.from_numpy(np.array(vid[0])).float().permute(2, 0, 1)[None, :, None].to(dev) / 127.5 - 1
        with torch.no_grad():
            z = vae.encode(x).latent_dist.mode()
            y = vae.decode(z).sample
        y = ((y[0, :, 0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        crop = y[:, x0:x0 + 640] if W >= 640 else np.array(Image.fromarray(y).resize((640, 480)))
        Image.fromarray(crop).save(out / (s.replace('/', '__') + '.png'))
    (out / 'FINISHED').write_text(json.dumps(dict(seconds=time.time() - t0, dry=a.dry)))


def cmd_read(a):
    """CPU: p_k = share of the K finished samples read as moved (moved only); reference = camera A's t_turn frame + masks."""
    sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    base = Path(a.out) / ('p%d' % a.point)
    p, per = {}, {}
    for s, fr in sorted(rr['frames'].items()):
        pins = sorted(int(k) for k in rr['pins'][s]) if s in rr['pins'] else []
        seeds = sorted(base.glob(s.replace('/', '__') + '/seed*/FINISHED'))
        if a.seeds:
            keep = {'seed%s' % x for x in a.seeds.split(',')}
            seeds = [x for x in seeds if x.parent.name in keep]
        if not seeds or not pins:
            continue
        seq = g.Seq(s)
        A = sm.Cam(seq, fr['camera'], fr['t_turn'])
        reads = []
        for fin in seeds:
            F = np.array(Image.open(fin.parent / 'readout_frame.png'))[..., :3]
            out, _ = read(F, A, pins)
            reads.append({k: not v['stayed'] for k, v in out.items()})
        for k in pins:
            v = [r[k] for r in reads if k in r]
            if v:
                p['%s|%d' % (s, k)] = float(np.mean(v)); per['%s|%d' % (s, k)] = len(v)
    json.dump(dict(point=a.point, seeds=a.seeds or 'all', K_per_pin=per, p=p, clips=str(base)), open(a.dest or (OO + '/T3/video_p%d.json' % a.point), 'w'))
    print('video p', a.point, 'pins', len(p), 'K min/max', min(per.values()) if per else None, max(per.values()) if per else None)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    u = sp.add_parser('units'); u.add_argument('--point', type=int, required=True); u.add_argument('--seeds', required=True)
    u.add_argument('--queue', required=True); u.add_argument('--every-second', action='store_true'); u.add_argument('--order', type=int, default=0)
    u.add_argument('--every-fourth', action='store_true'); u.add_argument('--model', default='1.3B', choices=['1.3B', '14B'])
    u.add_argument('--gate', default='', choices=['', 'belief'], help='belief: METHOD_RULES M3 (GVID) units')
    w = sp.add_parser('worker'); w.add_argument('--root', required=True); w.add_argument('--out', required=True); w.add_argument('--tag', required=True)
    w.add_argument('--dry', action='store_true'); w.add_argument('--deadline', type=float, default=0); w.add_argument('--smoke-spc', type=float, default=0); w.add_argument('--cpu-flag', default='')
    w.add_argument('--hard-end', type=float, default=0, help='epoch: no clip may end after this (job end minus a margin)')
    w.add_argument('--queues', default='main', help='queues read in this order, e.g. gated,main')
    r = sp.add_parser('requeue'); r.add_argument('--root', required=True); r.add_argument('--queues', default='prompt,probe')
    v = sp.add_parser('vae'); v.add_argument('--out', required=True); v.add_argument('--dry', action='store_true'); v.add_argument('--quick', action='store_true')
    rd = sp.add_parser('read'); rd.add_argument('--point', type=int, required=True); rd.add_argument('--out', required=True); rd.add_argument('--dest', default=''); rd.add_argument('--seeds', default='', help='comma list, e.g. 0,1,2,3 (default: all finished)')
    a = ap.parse_args()
    dict(units=cmd_units, worker=cmd_worker, requeue=cmd_requeue, vae=cmd_vae, read=cmd_read)[a.cmd](a)


if __name__ == '__main__':
    main()
