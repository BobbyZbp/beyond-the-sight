"""Probe RV2 (cards/PR9_builder_refine_render.md; decision.md C40 (c)): refine the scene-memory render (Tier 0) with the BASE video
model, no training (SDEdit-style). New file; sys_infer.py / e3_curve.py / sys_train.py are imported, never changed.

Per unit (recording, point, strength s; seed 0; ground-truth state):
  conditioning = EXACTLY the base row's (BASE = e3_curve.generate_clip, jobs/run_video/clips seed0): camera A look frames up to the
    look end, resampled 15 -> 16 fps, last <= 21 kept (mask 0), every later model frame grey 128 with mask 1 (E.build); same prompt,
    negative prompt, 832x480, n_frames from the clip's own gap, 30 steps, guidance 5, no LoRA. Asserted per clip (control video and
    mask equal E.build(look frames) pixel for pixel). No state picture enters the control video.
  start latents (the only difference to BASE): x0 = VAE latents (argmax, normalised exactly as WanVACEPipeline.prepare_video_latents)
    of an N-frame init video: model frames 0..nk-1 = the same look frames, model frames nk..N-1 = the T0 ground-truth picture
    (sys/t0/GT/p<k>/s0/<scene>/<camera A>/<t_return>.png, 640x480, drawn by t0_batch.py from a memory written with frames up to
    this point's look end only), each placed on the canvas as E.build places a real frame (640x480 centred, grey 128 side bands).
    No GT-state T0 CLIP exists (only this one return picture per recording and point), so every generated frame starts from the
    same still: frame map "model frame i >= nk <- T0 picture at t_return" (t0_frames(); swap it for a per-frame clip if one appears).
  noising: Wan's scheduler = UniPCMultistepScheduler, flow sigmas, flow_shift 3, 30 steps: sigma_j = 3u_j / (1 + 2u_j),
    u = linspace(1, 1/1000, 31)[:-1], sigma_0 -= 1e-6, sigma_30 = 0; t_j = int(1000 sigma_j).
    s = share of the 30 steps that are run: steps_run n = round(30 s) (stored in the unit: 9 / 15 / 21), start index k = 30 - n
    (= WanVideoToVideoPipeline.get_timesteps), and
        x_s = (1 - sigma_k) * x0 + sigma_k * eps          (= scheduler.add_noise(x0, eps, t_k), checked by `checknoise`)
    eps = randn of the pipeline's own latent shape from torch.Generator(dev).manual_seed(seed), float32: the same tensor the base
    row starts from (seed 0). Ends: n = 0 -> x0 unchanged; n = 30 -> eps exactly (sigma_0 = 1 - 1e-6 is not used there), i.e. the
    base row's start. Then the pipeline runs only steps k..29: the scheduler is a UniPC subclass (TruncUniPC) that cuts timesteps
    AND sigmas at k after set_timesteps (cutting only timesteps would break UniPC's lower_order_final count).
    WanVACEPipeline has NO strength / video-to-video entry (diffusers 0.43.0); WanVideoToVideoPipeline has one but takes no VACE
    look-frame conditioning, so its convention (get_timesteps + add_noise) is reproduced here around the VACE call.
  look frames: they stay as given in the control video (mask 0), as in BASE; in the start latents they are the VAE latents of the
    same real frames, noised like the rest; the clip's look frames are model output, as in BASE (nothing is pasted back).
Output (same layout and meta fields as sys_infer.py, so pa2_sheets.py / pilot750_score.py-style readers work by changing the row):
    <out>_<row>/p<point>/<scene __>/sample0_seed0/{clip.mp4, readout_frame.png, meta.json (+ "rv2"), FINISHED | FAILED}
Rows: RV2_s05, RV2_s03, RV2_s07 (unit file prefixes 01 / 02 / 03 = claim order: all of s = 0.5, then 0.3, then 0.7).

    python rv2_refine.py units --queue RUN/queue/main [--fold 0] [--points 0,2]        (login node; refuses to overwrite)
    python rv2_refine.py worker --root RUN --out RUN/clips --tag JOB_g0 [--dry] [--deadline EPOCH] [--hard-end EPOCH]
    python rv2_refine.py requeue --root RUN                                             (= e3_curve.cmd_requeue)
    python rv2_refine.py dryrun --root RUN [--n 2]     (CPU, no model: inputs of the first n todo units at full size, read only)
    python rv2_refine.py checknoise                    (CPU: formula vs scheduler, ends s=0 / s=1, truncated schedule, tiny pipe)
    python rv2_refine.py summary --root RUN --job J    (ledger line: clips, seconds per clip per strength, GPU occupancy)
"""
import argparse, gc, json, os, sys, time, traceback, socket
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_curve as C    # noqa: E402  (frozen; clip_spec, seen_items, real_frames, claim, cmd_requeue)
import sys_infer as SI  # noqa: E402  (frozen; control(), out_dir_for())
E = C.E
OO = C.OO
FPS_REAL = C.FPS_REAL
FOLDS = SI.FOLDS
STEPS = 30
T0GT = OO + '/sys/t0/GT'
T0DONE = OO + '/sys/t0/done'
GRID = [('RV2_s05', 0.5, 1), ('RV2_s03', 0.3, 2), ('RV2_s07', 0.7, 3)]     # (row, s, file prefix = claim order); C40 (c), fixed
GRID_B = [('RV2_s02', 0.2, '02b'), ('RV2_s01', 0.1, '02c')]   # C40b: lighter strengths, staged with `units --grid b`; claim order
                                                              # s05, s03, s02, s01, s07 (prefixes sort between 02_ and 03_)
VARIANT = 'RV2-SDEdit-T0still'


# ---------------------------------------------------------------- strength / noise (pure; checked by checknoise)
def plan(steps_run, steps=STEPS):
    """start index k of the full schedule (= WanVideoToVideoPipeline.get_timesteps with strength n/steps)."""
    assert 0 <= steps_run <= steps
    return steps - steps_run


def noised(x0, eps, sigma_k, steps_run, steps=STEPS):
    """x_s = (1 - sigma_k) x0 + sigma_k eps; n = 0 -> x0 unchanged, n = steps -> eps (the base row's start) exactly."""
    if steps_run == 0:
        return x0.clone()
    if steps_run == steps:
        return eps.clone()
    return (1.0 - sigma_k) * x0 + sigma_k * eps


def trunc_scheduler(base_sched, k):
    """a UniPCMultistepScheduler (same config) whose set_timesteps keeps only steps k.. (timesteps and sigmas cut together)."""
    from diffusers import UniPCMultistepScheduler

    class TruncUniPC(UniPCMultistepScheduler):
        rv2_skip = 0

        def set_timesteps(self, *a, **kw):
            super().set_timesteps(*a, **kw)
            k_ = self.rv2_skip
            if k_:
                self.timesteps = self.timesteps[k_:]
                self.sigmas = self.sigmas[k_:]
                self.num_inference_steps = len(self.timesteps)

    s = TruncUniPC.from_config(base_sched.config)
    s.rv2_skip = int(k)
    return s


def sched_table(steps=STEPS):
    """(timesteps, sigmas) of the real model's scheduler config (offline HF cache), full schedule."""
    from diffusers import UniPCMultistepScheduler
    sc = UniPCMultistepScheduler.from_pretrained(E.MODEL_ID, subfolder='scheduler')
    sc.set_timesteps(steps, device='cpu')
    return sc, sc.timesteps.clone(), sc.sigmas.clone()


# ---------------------------------------------------------------- T0 picture and init video
def t0_picture(spec, cam):
    """the GT-state T0 picture at t_return (camera A) and its memory's look end (leak guard: must be the unit's look end)."""
    if 'demo_state' in spec:                          # PR9c demo preview units only; probe units never carry this field
        return demo_t0_picture(spec, cam)
    sc = spec['scene']
    p = Path(T0GT) / ('p%d' % spec['point']) / 's0' / sc.replace('/', '__') / cam / ('%05d.png' % spec['t_return'])
    if '/TEST' in str(p) or '/train/' not in sc:
        raise RuntimeError('refused: not a TRAIN development recording: %s' % p)
    if not p.exists():
        raise FileNotFoundError('T0 GT picture missing: %s' % p)
    a = np.array(Image.open(p).convert('RGB'))
    if a.shape != (480, 640, 3):
        raise ValueError('T0 picture %s has shape %s' % (p, a.shape))
    dn = json.load(open(Path(T0DONE) / ('%s__p%d.json' % (sc.replace('/', '__'), spec['point']))))
    if int(dn['t_turn_memory']) != int(spec['look_end']) or dn['camera'] != cam or int(dn['t_return']) != int(spec['t_return']):
        raise ValueError('T0 unit does not match: memory look end %s vs %s, camera %s vs %s, t_return %s vs %s' % (
            dn['t_turn_memory'], spec['look_end'], dn['camera'], cam, dn['t_return'], spec['t_return']))
    return a, str(p), int(dn['t_turn_memory'])


# ---------------------------------------------------------------- PR9c (decision C47 (b)): demo PREVIEWS of sampled states, never scored
DEMO_SCENES = ['scene_00001', 'scene_00008', 'scene_00017', 'scene_00023', 'scene_00029', 'scene_00038']
DEMO_GRID = [('RV2DEMO_s05', 0.5, '09'), ('RV2DEMO_s03', 0.3, '10')]     # prefixes sort after every probe unit (01..03)
# state -> (sample index used in the output folder, DK1 picture row, DK1 sample folder); future 1 = SYS sample 0 (DK1, asserted there)
DEMO_STATES = [('f1', 0, 'SYS_A0', 0), ('f2', 1, 'SYSM', 1), ('f3', 2, 'SYSM', 2), ('f4', 3, 'SYSM', 3), ('naive', 4, 'NAIVE', 0),
               ('gt', 5, 'GT', 0)]


def demo_picture_path(row, s, p, sc, cam, tr):
    """scene-memory return picture of one state: GT = sys/t0/GT (as the probe); the others = the DK1 trajectory picture at t_return
    (dk1_demo.tpic's rule: SYS_A0 / NAIVE s0 from demo/tier0_v2/_traj when that folder exists, else demo/dk1/_traj)."""
    if row == 'GT':
        return Path(T0GT) / ('p%d' % p) / 's0' / sc.replace('/', '__') / cam / ('%05d.png' % tr)
    rel = Path(row) / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / ('%05d.png' % tr)
    old = Path(OO) / 'demo' / 'tier0_v2' / '_traj' / rel
    if row in ('SYS_A0', 'NAIVE') and s == 0 and old.parent.exists():
        return old
    return Path(OO) / 'demo' / 'dk1' / '_traj' / rel


def demo_t0_picture(spec, cam):
    """demo unit: its picture, plus the leak guard of the memory that drew it (t0_batch minimal export of this point: turn = look end)."""
    sc = spec['scene']; p = Path(spec['t0_picture'])
    if '/TEST' in str(p) or '/train/' not in sc:
        raise RuntimeError('refused: not a TRAIN development recording: %s' % p)
    if not p.exists():
        raise FileNotFoundError('demo picture missing: %s' % p)
    a = np.array(Image.open(p).convert('RGB'))
    if a.shape != (480, 640, 3):
        raise ValueError('demo picture %s has shape %s' % (p, a.shape))
    ed = Path(OO) / 'sys' / 't0' / '_export' / ('p%d' % spec['point']) / sc.split('/')[-1]
    tt = int(json.load(open(ed / 'look' / 'turn.json'))['t_turn']); camA = json.load(open(ed / 'scene.json'))['camera_A']
    if tt != int(spec['look_end']) or camA != cam:
        raise ValueError('demo memory does not match: look end %s vs %s, camera %s vs %s' % (tt, spec['look_end'], camA, cam))
    return a, str(p), tt


def cmd_units_demo(a):
    from rfr.gen3c_bridge import gs_cache as g
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    q = Path(a.queue) / 'todo'; q.mkdir(parents=True, exist_ok=True)
    nu, missing = 0, []
    for row, s, pre in DEMO_GRID:
        for p in (0, 2):
            for short in DEMO_SCENES:
                sc = 'bowling/train/' + short
                spec = C.clip_spec(p, sc)
                cam = sorted(g.Seq(sc).cam_ids)[0]
                assert rr[sc]['camera'] == cam and int(rr[sc]['t_return']) == spec['t_return']
                for st, k, prow, ps in DEMO_STATES:
                    pic = demo_picture_path(prow, ps, p, sc, cam, spec['t_return'])
                    if not pic.exists():
                        if row == DEMO_GRID[0][0]:
                            missing.append('%s p%d %s (%s)' % (short, p, st, pic))
                        continue
                    u = dict(spec, sample=k, seed=0, state_root=None, row=row, camera=cam, strength=s, steps_run=int(round(s * STEPS)),
                             steps=STEPS, t0_picture=str(pic), demo_state=st, demo_picture_row=prow, preview_only_never_scored=True,
                             variant=VARIANT + '-DEMO')
                    f = q / ('%s_%s_p%d_%s_%s.json' % (pre, row, p, short, st))
                    if f.exists():
                        raise SystemExit('refusing to overwrite %s' % f)
                    f.write_text(json.dumps(u)); nu += 1
    print('demo units', nu, 'in', q, '| missing pictures', len(missing))
    for m in missing:
        print('  missing', m)


def t0_frames(pic, nk, N):
    """per generated model frame nk..N-1: (picture, source). Only a still exists -> the return picture on every frame."""
    return [(pic, 't0_gt_t_return') for _ in range(nk, N)]


def init_video(real, t0f, N, H, W):
    """N frames: look frames then the T0 frames, each placed like a real frame by E.build (centred 640x480, grey bands)."""
    vid, _, _ = E.build(list(real) + [f for f, _ in t0f], N, H, W)
    return vid


def encode(pipe, vid, H, W, dev):
    """VAE latents of a frame list, argmax, normalised as WanVACEPipeline.prepare_video_latents ((z - mean) / std), float32."""
    import torch
    from diffusers.pipelines.wan.pipeline_wan_vace import retrieve_latents
    v = pipe.video_processor.preprocess_video(vid, H, W).to(device=dev, dtype=pipe.vae.dtype)
    with torch.no_grad():
        z = retrieve_latents(pipe.vae.encode(v), sample_mode='argmax').float()
    zd = pipe.vae.config.z_dim
    mean = torch.tensor(pipe.vae.config.latents_mean, device=dev, dtype=torch.float32).view(1, zd, 1, 1, 1)
    istd = 1.0 / torch.tensor(pipe.vae.config.latents_std, device=dev, dtype=torch.float32).view(1, zd, 1, 1, 1)
    return (z - mean) * istd


def latent_shape(pipe_like_tf_in, N, H, W):
    return (1, pipe_like_tf_in, (N - 1) // 4 + 1, H // 8, W // 8)


def inputs(spec, dry):
    """everything but the model: base control (asserted == E.build), T0 picture, frame map, init video, geometry, strength plan."""
    cam, idx, vid, msk, x0c, N, H, W, steps_si, ri, hold = SI.control(dict(spec, state_root=None), dry)
    _, _, real = C.real_frames(spec)
    if dry:
        real = real[-5:]
    ev, em, ex = E.build(real, N, H, W)
    same = ex == x0c and hold == [] and len(vid) == N and all((np.array(a) == np.array(b)).all() for a, b in zip(vid, ev)) \
        and all((np.array(a) == np.array(b)).all() for a, b in zip(msk, em))
    if not same:
        raise RuntimeError('control video / mask differ from the base row (E.build of the look frames)')
    pic, ppath, mem_end = t0_picture(spec, cam)
    nk = len(real)
    t0f = t0_frames(pic, nk, N)
    iv = init_video(real, t0f, N, H, W)
    steps = 10 if dry else STEPS                       # dry: tiny pipe, 10 steps so 0.3/0.5/0.7 run 3/5/7
    n_run = int(round(spec['strength'] * steps)) if dry else int(spec['steps_run'])
    if not dry:
        assert spec['steps'] == STEPS and n_run == int(round(spec['strength'] * STEPS))
    return dict(cam=cam, idx=idx, vid=vid, msk=msk, x0c=x0c, N=N, H=H, W=W, ri=ri, real=real, nk=nk, pic_path=ppath,
                mem_look_end=mem_end, iv=iv, steps=steps, n_run=n_run, k=plan(n_run, steps),
                frame_map=dict(look='model frames 0..%d <- real camera A frames %s' % (nk - 1, idx[-nk:]),
                               generated=('model frames %d..%d <- T0 GT picture at t_return %d (still; the only GT-state T0 render)' % (nk, N - 1, spec['t_return'])
                                          if 'demo_state' not in spec else 'model frames %d..%d <- scene-memory picture of demo state %s at t_return %d (still)' % (
                                              nk, N - 1, spec['demo_state'], spec['t_return'])),
                               readout_model_frame=int(ri), latent_boundary_clean=(nk - 1) % 4 == 0))


# ---------------------------------------------------------------- one clip
def generate_clip(pipe, dev, spec, out_dir, dry, base_sched):
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    t1 = time.time()
    d = inputs(spec, dry)
    N, H, W, k, n_run, steps = d['N'], d['H'], d['W'], d['k'], d['n_run'], d['steps']
    shape = latent_shape(pipe.transformer.config.in_channels, N, H, W)
    eps = randn_tensor(shape, generator=torch.Generator(device=dev).manual_seed(spec['seed']), device=torch.device(dev), dtype=torch.float32)
    x0 = encode(pipe, d['iv'], H, W, dev)
    if tuple(x0.shape) != shape:
        raise RuntimeError('T0 latents %s != generation latents %s' % (tuple(x0.shape), shape))
    sched = trunc_scheduler(base_sched, k)
    _, full_t, full_s = sched_full(base_sched, steps)
    sig = float(full_s[k])
    lat = noised(x0, eps, sig, n_run, steps)
    pipe.scheduler = sched
    ran = []
    def _cb(p_, i_, t_, ck):
        ran.append(int(t_)); return ck
    kw = dict(video=d['vid'], mask=d['msk'], height=H, width=W, num_frames=N, num_inference_steps=steps, guidance_scale=5.0,
              generator=torch.Generator(device=dev).manual_seed(spec['seed']), output_type='np', latents=lat, callback_on_step_end=_cb)
    if dry:
        g_ = torch.Generator().manual_seed(0)
        kw.update(prompt_embeds=torch.randn(1, 16, 32, generator=g_), negative_prompt_embeds=torch.randn(1, 16, 32, generator=g_))
    else:
        kw.update(prompt=E.PROMPT, negative_prompt=E.NEG)
    frames = pipe(**kw).frames[0]
    pipe.scheduler = base_sched
    if ran != [int(x) for x in full_t[k:]]:
        raise RuntimeError('timesteps run %s != schedule tail %s' % (ran, [int(x) for x in full_t[k:]]))
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    import imageio
    w_ = imageio.get_writer(str(out_dir / 'clip.mp4'), fps=E.FPS_MODEL); [w_.append_data(f) for f in frames]; w_.close()
    ri, x0c = d['ri'], d['x0c']
    rf = frames[ri][:, x0c:x0c + 640] if W >= 640 else np.array(Image.fromarray(frames[ri]).resize((640, 480)))
    Image.fromarray(rf).save(out_dir / 'readout_frame.png')
    sec = time.time() - t1
    rv2 = dict(variant=VARIANT, strength=spec['strength'], steps_run=n_run, start_index=k, t_start=int(full_t[k]) if k < steps else None,
               sigma_start=sig if 0 < n_run < steps else (1.0 if n_run == steps else 0.0), timesteps_run=ran,
               formula='x_s = (1 - sigma_k) x0 + sigma_k eps (n=0: x0; n=steps: eps)', t0_picture=d['pic_path'],
               t0_memory_look_end=d['mem_look_end'], frame_map=d['frame_map'], control='base row (E.build of the look frames), asserted',
               base_row='BASE jobs/run_video/clips/p<k>/<scene>/seed0', noise='randn seed %d = the base row start' % spec['seed'])
    (out_dir / 'meta.json').write_text(json.dumps(dict(spec, camera=d['cam'], real_frames_used=d['idx'], state_picture_frame=None,
                                                       hold_model_frames=[], readout_model_frame=int(ri), n_frames=N, fps_real=FPS_REAL,
                                                       height=H, width=W, steps=steps, prompt=E.PROMPT, dry=dry, model=E.MODEL_ID,
                                                       clip_seconds=sec, test_only_states=False, rv2=rv2), indent=1))
    (out_dir / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def sched_full(base_sched, steps):
    from diffusers import UniPCMultistepScheduler
    sc = UniPCMultistepScheduler.from_config(base_sched.config)
    sc.set_timesteps(steps, device='cpu')
    return sc, sc.timesteps.clone(), sc.sigmas.clone()


# ---------------------------------------------------------------- worker / units / requeue
def cmd_worker(a):
    import torch
    root, out = Path(a.root), Path(a.out)
    log = root / 'logs' / ('worker_%s.jsonl' % a.tag); log.parent.mkdir(parents=True, exist_ok=True)
    def wlog(**kw):
        with open(log, 'a') as f:
            f.write(json.dumps(dict(t=time.time(), **kw)) + '\n')
    pipe, dev = None, 'cpu'
    mem = lambda: (torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0.0
    rate, n = [], 0                     # s per (model frame x cost share); cost share = 0.15 + 0.85 x steps_run / 30 (prior 1.75 s)
    share = lambda u: 0.15 + 0.85 * float(u.get('strength', 1.0))
    def fits(u):
        est = (np.mean(rate) if rate else 1.75) * u['n_frames'] * share(u) * 1.2 + (0 if pipe is not None else 240)
        return not a.hard_end or time.time() + est < a.hard_end
    while True:
        if (root / 'STOP').exists() or (a.deadline and time.time() > a.deadline):
            break
        u = C.claim(root, 'main', a.tag, fits)
        if u is None:
            break
        spec = json.loads(u.read_text())
        od = SI.out_dir_for(out, spec); od.mkdir(parents=True, exist_ok=True)
        rec = dict(event='clip', unit=u.name, tag=a.tag, row=spec['row'], strength=spec['strength'])
        if (od / 'FINISHED').exists():
            rec.update(skipped=True)
        else:
            try:
                if pipe is None:
                    t0 = time.time(); pipe, dev = SI.load_pipe(a.dry, None); base_sched = pipe.scheduler
                    if dev == 'cuda':
                        torch.cuda.reset_peak_memory_stats()
                    wlog(event='loaded', seconds=time.time() - t0, host=socket.gethostname(), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'))
                sec = generate_clip(pipe, dev, spec, od, a.dry, base_sched)
                if (od / 'FAILED').exists():
                    os.rename(od / 'FAILED', od / ('FAILED_before_%d' % int(time.time())))
                rec.update(seconds=sec, n_frames=spec['n_frames'], peak_gib=mem()); rate.append(sec / spec['n_frames'] / share(spec))
            except Exception:
                (od / 'FAILED').write_text(traceback.format_exc()); rec.update(failed=True, error=traceback.format_exc().strip().splitlines()[-1])
                if pipe is not None:
                    pipe.scheduler = base_sched
                if dev == 'cuda':
                    gc.collect(); torch.cuda.empty_cache()
        done = u.parent.parent.parent / 'done'; done.mkdir(exist_ok=True)
        os.rename(u, done / u.name)
        wlog(**rec); n += 1
    wlog(event='exit', clips=n, peak_gib=mem())


def dev_fold(fold_k):
    fold = json.load(open(FOLDS))['fold']
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    sc = sorted(s for s, v in fold.items() if int(v) == fold_k and s in rr)
    assert all('/train/' in s for s in sc), 'TRAIN recordings only'
    return sc, rr


def cmd_units(a):
    from rfr.gen3c_bridge import gs_cache as g
    scenes, rr = dev_fold(a.fold)
    q = Path(a.queue) / 'todo'; q.mkdir(parents=True, exist_ok=True)
    nu, missing, written = 0, [], []
    for row, s, order in (GRID_B if a.grid == 'b' else GRID):
        n_run = int(round(s * STEPS))
        for p in [int(x) for x in a.points.split(',')]:
            dev_p = set(C.seen_items(p))
            for sc in scenes:
                if sc not in dev_p:
                    continue
                spec = C.clip_spec(p, sc)
                cam = sorted(g.Seq(sc).cam_ids)[0]
                assert rr[sc]['camera'] == cam and int(rr[sc]['t_return']) == spec['t_return'], (sc, rr[sc], cam, spec['t_return'])
                u = dict(spec, sample=0, seed=0, state_root=None, row=row, camera=cam, strength=s, steps_run=n_run, steps=STEPS,
                         t0_picture=str(Path(T0GT) / ('p%d' % p) / 's0' / sc.replace('/', '__') / cam / ('%05d.png' % spec['t_return'])),
                         variant=VARIANT)
                if not os.path.exists(u['t0_picture']):
                    missing.append(u['t0_picture'])
                pre = order if isinstance(order, str) else '%02d' % order
                f = q / ('%s_%s_p%d_k0_%s.json' % (pre, row, p, sc.split('/')[-1]))
                if f.exists():
                    raise SystemExit('refusing to overwrite %s' % f)
                f.write_text(json.dumps(u)); nu += 1; written.append(f.name)
    print('units', nu, 'in', q, '| recordings', len(scenes), '| T0 pictures missing', len(missing), missing[:3])
    print('first', written[:2], 'last', written[-2:])


def cmd_dryrun(a):
    """CPU, no model: inputs of the first n todo units at FULL size (control, frame map, init video, latent shape, noise level,
    output paths), read only (nothing claimed, nothing written)."""
    root = Path(a.root)
    todo = sorted(f for f in os.listdir(root / 'queue' / 'main' / 'todo') if f.startswith(a.prefix))
    sc, full_t, full_s = sched_table()
    print('schedule (30 steps, flow_shift %s): unique timesteps %s' % (sc.config.flow_shift, len(set(full_t.tolist())) == len(full_t)))
    for row, s, _ in GRID + GRID_B:
        n = int(round(s * STEPS)); k = plan(n)
        print('  %s: s=%.1f steps_run=%d start index k=%d t_k=%d sigma_k=%.4f (x_s = %.4f x0 + %.4f eps)' % (
            row, s, n, k, int(full_t[k]), float(full_s[k]), 1 - float(full_s[k]), float(full_s[k])))
    for f in todo[:a.n]:
        spec = json.loads((root / 'queue' / 'main' / 'todo' / f).read_text())
        t = time.time(); d = inputs(spec, False)
        sh = latent_shape(16, d['N'], d['H'], d['W'])
        iv0 = np.array(d['iv'][d['nk']]); ivr = np.array(d['iv'][d['ri']])
        pic = np.array(Image.open(d['pic_path']).convert('RGB'))
        print('unit %s (%.1f s)' % (f, time.time() - t))
        print('  scene %s point %d camera %s look_end %d t_return %d gap %d | T0 memory look end %d (== look_end: %s)' % (
            spec['scene'], spec['point'], d['cam'], spec['look_end'], spec['t_return'], spec['gap'], d['mem_look_end'],
            d['mem_look_end'] == spec['look_end']))
        print('  control: %d frames %dx%d, look frames %d (mask 0), == base E.build: True (asserted); readout model frame %d' % (
            d['N'], d['W'], d['H'], d['nk'], d['ri']))
        print('  frame map:', d['frame_map'])
        print('  init video %d frames; frame nk and readout frame carry the T0 picture in the centre: %s; side bands grey: %s' % (
            len(d['iv']), bool((iv0[:, d['x0c']:d['x0c'] + 640] == pic).all() and (ivr[:, d['x0c']:d['x0c'] + 640] == pic).all()),
            bool((iv0[:, :d['x0c']] == 128).all())))
        print('  latents', sh, '| strength', spec['strength'], 'steps_run', spec['steps_run'], 'k', plan(spec['steps_run']),
              'sigma_k %.4f' % float(full_s[plan(spec['steps_run'])]))
        print('  output', SI.out_dir_for(root / 'clips', spec))


def cmd_checknoise(a):
    """CPU checks of the noising formula and the truncated schedule (small random tensors, tiny random pipe)."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    ok = True
    def chk(c, msg):
        nonlocal ok
        print(('PASS ' if c else 'FAIL ') + msg); ok = ok and bool(c)
    sc, full_t, full_s = sched_table()
    chk(len(set(full_t.tolist())) == STEPS, '30 distinct timesteps (index_for_timestep unambiguous)')
    u = np.linspace(1, 1 / 1000, STEPS + 1)[:-1]; sg = 3 * u / (1 + 2 * u); sg[0] -= 1e-6
    chk(np.allclose(sg, full_s[:-1].numpy(), atol=1e-6) and float(full_s[-1]) == 0, 'sigmas = 3u/(1+2u), u = linspace(1, 1/1000, 31)[:-1]')
    g = torch.Generator().manual_seed(1)
    x0 = torch.randn(1, 16, 3, 6, 10, generator=g); eps = torch.randn(1, 16, 3, 6, 10, generator=g)
    for n in (3, 6, 9, 15, 21):
        k = plan(n); mine = noised(x0, eps, float(full_s[k]), n)
        sc.set_timesteps(STEPS, device='cpu')
        ref = sc.add_noise(x0, eps, full_t[k:k + 1])
        chk(torch.allclose(mine, ref, atol=1e-6), 's=%.1f (n=%d, k=%d, sigma %.4f): formula == scheduler.add_noise(x0, eps, t_k=%d), max diff %.2e' % (
            n / STEPS, n, k, float(full_s[k]), int(full_t[k]), float((mine - ref).abs().max())))
    chk(torch.equal(noised(x0, eps, 0.0, 0), x0), 's=0: returns the T0 latents unchanged (bitwise)')
    chk(torch.equal(noised(x0, eps, float(full_s[0]), STEPS), eps), 's=1: returns eps (bitwise)')
    # truncated UniPC == the WanVideoToVideoPipeline way (full schedule, start at t_k), with a fixed fake model output
    for n in (3, 6, 9, 15, 21, 30):
        k = plan(n); f = lambda x, t: torch.tanh(x * 0.7 + float(t) / 1000.0)
        A = trunc_scheduler(sc, k); A.set_timesteps(STEPS, device='cpu'); xa = noised(x0, eps, float(full_s[k]), n); ta = []
        for t in A.timesteps:
            xa = A.step(f(xa, t), t, xa, return_dict=False)[0]; ta.append(int(t))
        Bs = trunc_scheduler(sc, 0); Bs.set_timesteps(STEPS, device='cpu'); xb = noised(x0, eps, float(full_s[k]), n)
        for t in Bs.timesteps[k:]:
            xb = Bs.step(f(xb, t), t, xb, return_dict=False)[0]
        chk(torch.equal(xa, xb) and ta == [int(x) for x in full_t[k:]] and len(ta) == n,
            'n=%d: truncated scheduler runs %d steps t=%d..%d, result == full schedule started at t_k (bitwise)' % (n, len(ta), ta[0], ta[-1]))
    # s=1 start == the base row's start, and the full RV2 path at s=1 == the plain base call (tiny random pipe, CPU)
    pipe = E.tiny_pipe(); base = pipe.scheduler
    H, W, N = 96, 160, 17
    shape = latent_shape(pipe.transformer.config.in_channels, N, H, W)
    e1 = randn_tensor(shape, generator=torch.Generator(device='cpu').manual_seed(0), device=torch.device('cpu'), dtype=torch.float32)
    e2 = pipe.prepare_latents(1, pipe.transformer.config.in_channels, H, W, N, torch.float32, torch.device('cpu'),
                              torch.Generator(device='cpu').manual_seed(0), None)
    chk(torch.equal(e1, e2), 's=1: eps == the pipeline\'s own start latents for seed 0 (bitwise), shape %s' % (tuple(e1.shape),))
    rng = np.random.default_rng(0)
    real = [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(5)]
    vid, msk, _ = E.build(real, N, H, W)
    gp = torch.Generator().manual_seed(0)
    pe, ne = torch.randn(1, 16, 32, generator=gp), torch.randn(1, 16, 32, generator=gp)
    kw = dict(video=vid, mask=msk, height=H, width=W, num_frames=N, num_inference_steps=4, guidance_scale=5.0, output_type='np',
              prompt_embeds=pe, negative_prompt_embeds=ne)
    plain = pipe(generator=torch.Generator().manual_seed(0), **kw).frames[0]
    pipe.scheduler = trunc_scheduler(base, 0)
    rv = pipe(generator=torch.Generator().manual_seed(0), latents=noised(None, e1, 1.0, 4, 4), **kw).frames[0]
    pipe.scheduler = base
    chk(np.array_equal(plain, rv), 'tiny pipe: RV2 path at s=1 (eps start, untruncated) == plain base call, output bitwise equal')
    pic = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    iv = init_video(real, t0_frames(pic, 5, N), N, H, W)
    x0t = encode(pipe, iv, H, W, 'cpu')
    chk(tuple(x0t.shape) == shape, 'T0 latents shape %s == generation latents shape' % (tuple(x0t.shape),))
    pipe.scheduler = trunc_scheduler(base, 4)
    out0 = pipe(generator=torch.Generator().manual_seed(0), latents=noised(x0t, e1, 0.0, 0, 4), **kw).frames[0]
    pipe.scheduler = base
    chk(out0.shape[0] == N, 'tiny pipe: s=0 (0 steps) runs and decodes the T0 latents (%d frames)' % out0.shape[0])
    print('CHECKNOISE', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def cmd_summary(a):
    """one ledger-ready line from the worker logs and the nvidia-smi samples of job a.job."""
    root = Path(a.root)
    clips, per = 0, {}
    for f in sorted((root / 'logs').glob('worker_%s_g*.jsonl' % a.job)):
        for l in open(f):
            r = json.loads(l)
            if r.get('event') == 'clip' and 'seconds' in r:
                clips += 1; per.setdefault(r['row'], []).append(r['seconds'])
    fails = sum(1 for f in sorted((root / 'logs').glob('worker_%s_g*.jsonl' % a.job)) for l in open(f) if '"failed": true' in l)
    occ = mu = None; smi = root / 'logs' / ('smi_%s.csv' % a.job)
    if smi.exists():
        rows = [l.split(',') for l in open(smi) if l.strip()]
        u = [float(r[2]) for r in rows if len(r) > 2]
        occ = sum(x > 10 for x in u) / max(len(u), 1); mu = sum(u) / max(len(u), 1) / 100
    sp = ' '.join('%s %d clips %.1f s/clip;' % (k, len(v), float(np.mean(v))) for k, v in sorted(per.items()))
    left = len(os.listdir(root / 'queue' / 'main' / 'todo')) if (root / 'queue' / 'main' / 'todo').exists() else -1
    print('RV2 job %s: clips %d, failed %d, %s GPU occupancy %s, mean util %s, todo left %d' % (
        a.job, clips, fails, sp, None if occ is None else round(occ, 3), None if mu is None else round(mu, 3), left))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    u = sp.add_parser('units'); u.add_argument('--queue', required=True); u.add_argument('--fold', type=int, default=0)
    u.add_argument('--points', default='0,2'); u.add_argument('--grid', default='a', choices=['a', 'b'], help='a: C40 grid; b: C40b s=0.2, 0.1')
    w = sp.add_parser('worker'); w.add_argument('--root', required=True); w.add_argument('--out', required=True); w.add_argument('--tag', required=True)
    w.add_argument('--dry', action='store_true'); w.add_argument('--deadline', type=float, default=0); w.add_argument('--hard-end', type=float, default=0)
    r = sp.add_parser('requeue'); r.add_argument('--root', required=True)
    d = sp.add_parser('dryrun'); d.add_argument('--root', required=True); d.add_argument('--n', type=int, default=2)
    d.add_argument('--prefix', default='', help='only todo units whose file name starts with this (e.g. 09_)')
    ud = sp.add_parser('units_demo'); ud.add_argument('--queue', required=True)
    sp.add_parser('checknoise')
    s = sp.add_parser('summary'); s.add_argument('--root', required=True); s.add_argument('--job', required=True)
    a = ap.parse_args()
    dict(units=cmd_units, units_demo=cmd_units_demo, worker=cmd_worker, requeue=C.cmd_requeue, dryrun=cmd_dryrun, checknoise=cmd_checknoise,
         summary=cmd_summary)[a.cmd](a)


if __name__ == '__main__':
    main()
