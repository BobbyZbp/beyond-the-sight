"""PR3 (decision.md C22, card cards/PR3_probe_latent.md; PROBE, exploratory): hidden states of base VACE-1.3B's denoising
transformer at the objects' locations, captured with forward hooks during an ORDINARY generation run of the base row.
Inputs = exactly the base VACE-1.3B row (jobs/run_video/clips, C18 BASE) at seed 0: spec = sys_probe_curve.clip_spec(point,
scene) + seed 0, no prompt / edit / row field, so sys_probe_curve.generate_clip (the base2 worker path; bit-identical to
e3_curve.generate_clip for unedited units, methods/base2_rows.md) runs with the default PROMPT/NEG, 832x480, 30 steps,
guidance 5, seed-0 noise. The clip itself is written to probes/pr3/clips (never into run_video).

Hooks (registered once on pipe.transformer; the pipe is loaded once per worker):
  - forward pre-hook on the transformer: counts calls, reads the latent grid (T, H/2, W/2 tokens) from the input shape and the
    timestep. Guidance 5 => classifier-free guidance => 2 calls per step: even call = conditional (prompt) pass, odd = negative.
  - forward hooks on transformer.blocks[d], d in DEPTHS = (L//6, L//2, 5L//6) = (5, 15, 25) for L = 30 (centres of the first,
    middle and last third). A block hook sees the block OUTPUT; the VACE hint is added after even blocks (vace_layers 0,2,..,28)
    outside the block; 5/15/25 are odd, so their output is the residual stream itself.
  - captured: conditional pass at steps (0, n//2, n-1) = (0, 15, 29) of the normal schedule; the whole token map (T, Hp, Wp, D)
    is copied to CPU as float16 (GPU memory unchanged) and pooled after the clip is written.
Pooling per object (truth objects of T2/scores/pins_p{k}.json FROZEN rows): mask = camera A DAM4SAM ids at the last look frame
(sm.Cam(seq, cam, look_end).ids, as the read-out / gate masks), placed on the 832x480 canvas at x0 = 96 (dry: resized, as
e3 build()), token (y, x) selected if its centre pixel (16y+8, 16x+8) lies inside; < 1 token -> the token nearest the mask
centroid. Empty mask at look_end -> the latest earlier camera-A frame with pixels of that object (frame stored); none -> NaN.
Latent frame of model frame f = (f + 3) // 4 (Wan VAE: frame 0 alone, then groups of 4). Frame kinds: 'look' = latent frame
of model frame n_context - 1 (last look frame), 'return' = latent frame of readout_model_frame (nearest t_return).
Output per unit (one recording x point): probes/pr3/feats/p{k}/<scene__>.npz (written to .tmp then renamed):
  feats (n_obj, 3 depths, 3 steps, 2 kinds, D) float16; objects, n_tokens, fallback (0 inside / 1 nearest / 2 earlier frame /
  3 none), mask_frame, mask_px, obj_rc (mask centroid, token units), ball_rc, dist_ball (token units), depths, steps,
  timesteps (all calls), latent_frames, grid, n_context, readout_model_frame, scene, point, seed, dry, hidden_dim.
Commands (login node: units / specs / geom / maskgrid / hookcheck / dry worker; GPU node: worker / requeue / check):
  python pr3_extract.py units [--root R]                  stage 252 units (126 dev x {+0,+2}); never overwrites
  python pr3_extract.py specs                             CPU: staged specs vs the base row's seed-0 meta.json
  python pr3_extract.py geom --out F.json                 CPU: token mapping + fallback counts for all 252 units
  python pr3_extract.py maskgrid --png P                  CPU: picture of the mask -> token grid (3 recordings)
  python pr3_extract.py hookcheck                         CPU: real 1.3B transformer, tiny input, hooks + shapes
  python pr3_extract.py worker --root R --feats F --clips C --tag T [--hard-end E] [--deadline E] [--dry] [--max-units N]
  python pr3_extract.py requeue --root R                  stale claims of dead jobs back to todo
  python pr3_extract.py check --feats F --units U1,U2 [--base-clips C] [--dry]   smoke checks (exit 1 on failure)
"""
import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys_probe_curve as E  # noqa: E402  (clip_spec, generate_clip, load_pipe, claim, real_frames, ball_ids, E.E = e3 module)

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
PR3 = OO + '/probes/pr3'
RUN = OO + '/jobs/run_pr3'
BASE_CLIPS = OO + '/jobs/run_video/clips'
POINTS = (0, 2)
KINDS = ('look', 'return')
TOK = 16                     # pixels per token side: VAE x8, patch 2
SNAP = '/pscratch/sd/b/bobby/rfr_b/cache/hf/hub/models--Wan-AI--Wan2.1-VACE-1.3B-diffusers/snapshots/ec4d2cb062b548996b179d493fdd05340de702a1'   # local copy (hookcheck only)
S_PER_FRAME = 1.9            # s per model frame on one A100 (measured 1.72-1.78 in run_video) + hook copy margin


def depths(L):
    d = (L // 6, L // 2, (5 * L) // 6)
    assert len(set(d)) == 3, d
    return d


def steps_of(n):
    return (0, n // 2, n - 1)


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def truth_objects(point):
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    out = {}
    for o in P:
        if o['method'] == 'FROZEN':
            out.setdefault(o['scene'], []).append(int(o['object']))
    return {s: sorted(v) for s, v in out.items()}


def unit_name(point, scene):
    return 'pr3_p%d_s0_%s.json' % (point, scene.split('/')[-1])


def make_spec(point, scene, objs):
    return dict(E.clip_spec(point, scene), seed=0, model='1.3B', objects=objs, pr3=True)


# ---------------------------------------------------------------- geometry
def canvas_mask(m, H, W):
    """camera mask (480x640 bool) -> model canvas (H x W), as e3 build(): centred at x0 when W >= 640, else resized."""
    from PIL import Image
    if W >= 640:
        x0 = (W - 640) // 2
        c = np.zeros((H, W), bool); c[:, x0:x0 + m.shape[1]] = m[:H]
        return c
    return np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0


def tokens_of(cm, Hp, Wp):
    """canvas mask -> (flat token indices within one latent frame, fallback 0/1, centroid (y, x) in token units)"""
    H, W = cm.shape
    sy, sx = H / Hp, W / Wp
    cy = ((np.arange(Hp) + .5) * sy).astype(int); cx = ((np.arange(Wp) + .5) * sx).astype(int)
    inside = cm[cy[:, None], cx[None, :]]
    ys, xs = np.nonzero(cm)
    cen = (ys.mean() / sy - .5, xs.mean() / sx - .5)
    if inside.any():
        yy, xx = np.nonzero(inside)
        return yy * Wp + xx, 0, cen
    ty = int(np.clip(np.round(cen[0]), 0, Hp - 1)); tx = int(np.clip(np.round(cen[1]), 0, Wp - 1))
    return np.array([ty * Wp + tx]), 1, cen


def object_geometry(spec, H, W, Hp, Wp):
    """per truth object: token indices (one latent frame), fallback code, mask frame, pixels, centroid; ball centroid."""
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    seq = g.Seq(spec['scene'])                                 # refuses anything outside TRAIN
    cam = sorted(seq.cam_ids)[0]
    cache = {}

    def ids(f):
        if f not in cache:
            try:
                cache[f] = sm.Cam(seq, cam, f).ids
            except Exception:
                cache[f] = None
        return cache[f]
    look = spec['look_end']

    def mask_for(k):
        for f in range(look, max(look - 40, -1), -1):          # look_end first, then the latest earlier frame with pixels
            a = ids(f)
            if a is not None and (a == k).any():
                return a == k, f
        return None, -1
    out = []
    for k in spec['objects']:
        m, f = mask_for(k)
        if m is None:
            out.append(dict(obj=k, idx=None, fb=3, frame=-1, px=0, rc=(np.nan, np.nan))); continue
        cm = canvas_mask(m, H, W)
        if not cm.any():
            out.append(dict(obj=k, idx=None, fb=3, frame=f, px=int(m.sum()), rc=(np.nan, np.nan))); continue
        idx, fb, cen = tokens_of(cm, Hp, Wp)
        out.append(dict(obj=k, idx=idx, fb=fb if f == look else 2, frame=f, px=int(m.sum()), rc=cen))
    b = E.ball_ids(spec['scene'])
    bm, bf = mask_for(b[0][0]) if len(b) == 1 else (None, -1)
    if bm is not None and canvas_mask(bm, H, W).any():
        brc = tokens_of(canvas_mask(bm, H, W), Hp, Wp)[2]
    else:
        brc = (np.nan, np.nan)
    return out, dict(ball_id=b[0][0] if len(b) == 1 else -1, ball_frame=bf, ball_rc=brc, camera=cam)


def latent_frame(f):
    return (f + 3) // 4


# ---------------------------------------------------------------- hooks
class Capture:
    """pre-hook on the transformer (call counter, grid, timestep) + forward hooks on blocks[d]; keeps the conditional pass
    (even call) of the chosen steps as CPU float16 (T, Hp, Wp, D)."""

    def __init__(self, tf, n_steps, cfg=True):
        self.L = len(tf.blocks); self.depths = depths(self.L); self.steps = steps_of(n_steps); self.cfg = cfg
        self.n_steps = n_steps
        self.handles = [tf.register_forward_pre_hook(self._pre, with_kwargs=True)]
        for d in self.depths:
            self.handles.append(tf.blocks[d].register_forward_hook(self._post(d)))
        self.reset()

    def reset(self):
        self.calls, self.grid, self.timesteps, self.store, self.cur = 0, None, [], {}, -1

    def _pre(self, mod, args, kwargs):
        hs = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        _, _, T, H, W = hs.shape
        pt, ph, pw = mod.config.patch_size
        self.grid = (T // pt, H // ph, W // pw)
        ts = kwargs['timestep'] if 'timestep' in kwargs else args[1]
        self.timesteps.append(float(ts.flatten()[0]))
        self.cur = self.calls; self.calls += 1

    def _post(self, d):
        def hook(mod, inp, out):
            c = self.cur
            if self.cfg and c % 2 == 1:
                return
            step = c // 2 if self.cfg else c
            for si, s in enumerate(self.steps):
                if s == step:
                    T, Hp, Wp = self.grid
                    x = out[0].detach().reshape(T, Hp, Wp, -1).to('cpu', dtype=__import__('torch').float16).clone()
                    self.store[(d, si)] = x                    # dry (2 steps): middle and last are the same step
        return hook

    def verify(self):
        want = self.n_steps * (2 if self.cfg else 1)
        assert self.calls == want, ('transformer calls', self.calls, want)
        if self.cfg:
            assert all(self.timesteps[2 * i] == self.timesteps[2 * i + 1] for i in range(self.n_steps)), 'cond/uncond pairs'
        assert len(self.store) == 9, sorted(self.store)

    def remove(self):
        for h in self.handles:
            h.remove()


def pool(cap, geo, frames):
    """-> feats (n_obj, 3, 3, 2, D) float16, NaN rows for objects without a mask"""
    T, Hp, Wp = cap.grid
    D = next(iter(cap.store.values())).shape[-1]
    F = np.full((len(geo), 3, 3, 2, D), np.nan, np.float32)
    for (d, si), x in cap.store.items():
        di = cap.depths.index(d)
        flat = x.float().reshape(T, Hp * Wp, D).numpy()
        for ki, lf in enumerate(frames):
            for oi, o in enumerate(geo):
                if o['idx'] is not None:
                    F[oi, di, si, ki] = flat[lf, o['idx']].mean(0)
    return F.astype(np.float16)


# ---------------------------------------------------------------- one unit
def run_unit(pipe, dev, cap, spec, feats_root, clips_root, dry):
    sc = spec['scene'].replace('/', '__')
    od = Path(clips_root) / ('p%d' % spec['point']) / sc / 'seed0'; od.mkdir(parents=True, exist_ok=True)
    for f in ('FINISHED', 'FAILED'):
        if (od / f).exists():
            (od / f).unlink()                                  # a clip without its npz is generated again
    cap.reset()
    sec = E.generate_clip(pipe, dev, spec, 0, od, dry)
    cap.verify()
    meta = json.load(open(od / 'meta.json'))
    T, Hp, Wp = cap.grid
    H, W = meta['height'], meta['width']
    n_ctx = meta['context_check']['n_context']
    lf = [min(latent_frame(n_ctx - 1), T - 1), min(latent_frame(meta['readout_model_frame']), T - 1)]
    geo, gb = object_geometry(spec, H, W, Hp, Wp)
    F = pool(cap, geo, lf)
    rc = np.array([o['rc'] for o in geo], float)
    brc = np.array(gb['ball_rc'], float)
    out = Path(feats_root) / ('p%d' % spec['point']); out.mkdir(parents=True, exist_ok=True)
    tmp = out / (sc + '.tmp.npz')
    np.savez(tmp, feats=F, objects=np.array([o['obj'] for o in geo]), n_tokens=np.array([0 if o['idx'] is None else len(o['idx']) for o in geo]),
             fallback=np.array([o['fb'] for o in geo]), mask_frame=np.array([o['frame'] for o in geo]), mask_px=np.array([o['px'] for o in geo]),
             obj_rc=rc, ball_rc=brc, dist_ball=np.sqrt(((rc - brc[None]) ** 2).sum(1)), ball_id=gb['ball_id'], ball_frame=gb['ball_frame'],
             depths=np.array(cap.depths), steps=np.array(cap.steps), n_blocks=cap.L, timesteps=np.array(cap.timesteps), kinds=np.array(KINDS),
             latent_frames=np.array(lf), grid=np.array(cap.grid), n_context=n_ctx, readout_model_frame=meta['readout_model_frame'],
             scene=spec['scene'], point=spec['point'], seed=0, dry=dry, hidden_dim=F.shape[-1], camera=gb['camera'], clip_seconds=sec,
             branch=np.array('conditional (prompt) pass, block output'))
    os.rename(tmp, out / (sc + '.npz'))
    cap.store = {}
    return sec, F.shape


# ---------------------------------------------------------------- commands
def cmd_units(a):
    q = Path(a.root) / 'queue' / 'pr3'
    (q / 'todo').mkdir(parents=True, exist_ok=True)
    dev = dev_list(); assert len(dev) == 126, len(dev)
    n = 0
    for p in POINTS:
        TO = truth_objects(p)
        for s in dev:
            k = unit_name(p, s)
            if (q / 'todo' / k).exists() or (q / 'done' / k).exists() or (q / 'failed' / k).exists() or list(q.glob('claimed/*/' + k)):
                continue
            tmp = q / 'todo' / (k + '.tmp'); tmp.write_text(json.dumps(make_spec(p, s, TO[s]))); os.rename(tmp, q / 'todo' / k); n += 1
    print('staged', n, 'new units in', q / 'todo', '| todo now', len(os.listdir(q / 'todo')))


def cmd_specs(a):
    """staged inputs vs the base row (C18 BASE = run_video clips, seed 0): spec fields, real frames, read-out frame, prompt"""
    q = Path(a.root) / 'queue' / 'pr3' / 'todo'
    bad, n, short = [], 0, []
    for f in sorted(os.listdir(q)):
        u = json.load(open(q / f))
        m = json.load(open('%s/p%d/%s/seed0/meta.json' % (BASE_CLIPS, u['point'], u['scene'].replace('/', '__'))))
        for k in ('point', 'scene', 't_turn', 'look_end', 't_return', 'gap', 'n_frames', 'seed'):
            if u[k] != m[k]:
                bad.append((f, k, u[k], m[k]))
        cam, idx, _ = E.real_frames(u)
        ret = len(idx) - 1 + int(round(u['gap'] * E.E.FPS_MODEL / E.FPS_REAL))
        if idx != m['real_frames_used'] or cam != m['camera'] or min(ret, u['n_frames'] - 1) != m['readout_model_frame'] \
                or m['prompt'] != E.E.PROMPT or m['steps'] != 30 or (m['height'], m['width']) != (480, 832) or m.get('edit') or 'prompt' in u:
            bad.append((f, 'frames/camera/readout/prompt/steps/size'))
        if len(idx) < E.E.KEEP:
            short.append((f, len(idx)))
        n += 1
    print('units checked', n, '| mismatches', len(bad), bad[:5], '| units with < 21 context frames', len(short), short[:5])
    return 1 if bad else 0


def cmd_geom(a):
    q = Path(a.root) / 'queue' / 'pr3' / 'todo'
    res, fb = {}, {0: 0, 1: 0, 2: 0, 3: 0}
    ntok = []
    for f in sorted(os.listdir(q)):
        u = json.load(open(q / f))
        geo, gb = object_geometry(u, 480, 832, 30, 52)
        for o in geo:
            fb[o['fb']] += 1
            ntok.append(0 if o['idx'] is None else len(o['idx']))
        res[f] = dict(fallback=[o['fb'] for o in geo], n_tokens=[0 if o['idx'] is None else len(o['idx']) for o in geo],
                      ball_frame=gb['ball_frame'], look_end=u['look_end'])
    nb = sum(r['ball_frame'] != r['look_end'] for r in res.values())
    summ = dict(units=len(res), objects=len(ntok), fallback_counts={'inside': fb[0], 'nearest_token': fb[1], 'earlier_frame': fb[2], 'none': fb[3]},
                tokens_mean=float(np.mean(ntok)), tokens_hist={int(k): int(v) for k, v in zip(*np.unique(ntok, return_counts=True))},
                ball_not_at_look_end=int(nb))
    print(json.dumps(summ))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(summary=summ, units=res), indent=0))


def cmd_maskgrid(a):
    """picture: camera A last look frame on the 832x480 canvas, 52x30 token grid, each object's mask and its selected tokens"""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    TO = truth_objects(0)
    scenes = a.scenes.split(',')
    fig, ax = plt.subplots(len(scenes), 1, figsize=(13, 7.8 * len(scenes)))
    ok = True
    for i, s in enumerate(scenes):
        u = make_spec(0, s, TO[s])
        geo, gb = object_geometry(u, 480, 832, 30, 52)
        seq = g.Seq(s); C = sm.Cam(seq, gb['camera'], u['look_end'])
        vid, _, x0 = E.E.build([C.rgb], 1, 480, 832)
        im = np.array(vid[0]).astype(float) / 255 * 0.55
        cols = plt.cm.tab20(np.linspace(0, 1, 20))[:, :3]
        for j, o in enumerate(geo):
            m = canvas_mask(C.ids == o['obj'], 480, 832) if o['frame'] == u['look_end'] else np.zeros((480, 832), bool)
            im[m] = 0.35 * im[m] + 0.65 * cols[j % 20]
            if o['idx'] is not None:                           # check: every selected token's centre is in the mask (inside rule)
                cm = canvas_mask(sm.Cam(seq, gb['camera'], o['frame']).ids == o['obj'], 480, 832)
                ys, xs = np.divmod(o['idx'], 52)
                if o['fb'] in (0, 2):
                    ok &= bool(cm[ys * 16 + 8, xs * 16 + 8].all())
        ax[i].imshow(im, extent=(0, 832, 480, 0))
        for y in range(0, 481, 16):
            ax[i].axhline(y, color='w', lw=.2)
        for x in range(0, 833, 16):
            ax[i].axvline(x, color='w', lw=.2)
        for j, o in enumerate(geo):
            if o['idx'] is None:
                continue
            for t in o['idx']:
                y, x = divmod(int(t), 52)
                ax[i].add_patch(plt.Rectangle((x * 16, y * 16), 16, 16, fill=False, ec=cols[j % 20], lw=1.6, ls='-' if o['fb'] == 0 else '--'))
            ax[i].text(o['rc'][1] * 16 + 8, o['rc'][0] * 16 - 6, '%d%s' % (o['obj'], {0: '', 1: '*', 2: '^', 3: 'x'}[o['fb']]), color='w', fontsize=7)
        ax[i].plot(gb['ball_rc'][1] * 16 + 8, gb['ball_rc'][0] * 16 + 8, 'w+', ms=12)
        ax[i].set_title('%s  look_end %d  (box = selected 16x16 token; solid: centre inside mask, dashed: nearest token (*) or '
                        'earlier frame (^); + ball centroid)' % (s, u['look_end']), fontsize=8)
        ax[i].set_xlim(0, 832); ax[i].set_ylim(480, 0)
        print(s, 'objects', len(geo), 'fallback', [o['fb'] for o in geo], 'tokens', [0 if o['idx'] is None else len(o['idx']) for o in geo])
    Path(a.png).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(a.png, dpi=110)
    print('inside-rule check', 'PASS' if ok else 'FAIL', '->', a.png)
    return 0 if ok else 1


def cmd_hookcheck(a):
    """real VACE-1.3B transformer weights on CPU (bf16 -> float32), one tiny forward pair (cond + uncond) per 'step':
    module names hooked, output shapes, call counting"""
    import torch
    from diffusers.models.transformers.transformer_wan_vace import WanVACETransformer3DModel
    t0 = time.time()
    tf = WanVACETransformer3DModel.from_pretrained(SNAP + '/transformer', torch_dtype=torch.float32).eval()
    names = {m: n for n, m in tf.named_modules()}
    n_steps = 3
    cap = Capture(tf, n_steps)
    hooked = [names[tf.blocks[d]] for d in cap.depths]
    g_ = torch.Generator().manual_seed(0)
    x = torch.randn(1, 16, 3, 4, 6, generator=g_); c = torch.randn(1, 96, 3, 4, 6, generator=g_)
    e = torch.randn(1, 8, 4096, generator=g_)
    with torch.no_grad():
        for st in range(n_steps):
            for _ in range(2):
                tf(hidden_states=x, timestep=torch.tensor([999 - 300 * st]), encoder_hidden_states=e, control_hidden_states=c, return_dict=False)
    cap.verify()
    shp = {('blocks.%d' % d, s): tuple(v.shape) for (d, s), v in cap.store.items()}
    print(json.dumps(dict(n_blocks=cap.L, vace_layers=list(tf.config.vace_layers), hooked=hooked, steps=cap.steps, grid=cap.grid,
                          shapes={'%s/step%d' % k: v for k, v in shp.items()}, hidden_dim=tf.config.num_attention_heads * tf.config.attention_head_dim,
                          seconds=round(time.time() - t0, 1))))
    assert all(v == (3, 2, 3, 1536) for v in shp.values()) and hooked == ['blocks.5', 'blocks.15', 'blocks.25']
    assert not set(cap.depths) & set(tf.config.vace_layers)
    print('hookcheck PASS')


def cmd_worker(a):
    import torch
    root = Path(a.root)
    log = root / 'logs' / ('worker_%s.jsonl' % a.tag); log.parent.mkdir(parents=True, exist_ok=True)

    def wlog(**kw):
        with open(log, 'a') as f:
            f.write(json.dumps(dict(kw, time=time.strftime('%F %T'))) + '\n')
    t0 = time.time()
    pipe, dev = E.load_pipe(a.dry)
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    cap = Capture(pipe.transformer, 2 if a.dry else 30)        # generate_clip: 2 steps dry, 30 real
    wlog(event='loaded', seconds=time.time() - t0, host=socket.gethostname(), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
         depths=cap.depths, steps=cap.steps)
    mem = lambda: (torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0.0
    fits = lambda u: not a.hard_end or time.time() + S_PER_FRAME * u['n_frames'] * 1.2 < a.hard_end
    n = 0
    while True:
        if (root / 'STOP').exists() or (a.deadline and time.time() > a.deadline) or (a.max_units and n >= a.max_units):
            break
        u = E.claim(root, 'pr3', a.tag, fits)
        if u is None:
            break
        spec = json.loads(u.read_text())
        npz = Path(a.feats) / ('p%d' % spec['point']) / (spec['scene'].replace('/', '__') + '.npz')
        rec = dict(event='unit', unit=u.name, tag=a.tag)
        dest = 'done'
        if npz.exists():
            rec.update(skipped=True)
        else:
            try:
                sec, shp = run_unit(pipe, dev, cap, spec, a.feats, a.clips, a.dry)
                rec.update(seconds=sec, n_frames=spec['n_frames'], feats_shape=list(shp), peak_gib=mem())
            except Exception:
                tb = traceback.format_exc(); dest = 'failed'
                rec.update(failed=True, error=tb.splitlines()[-1])
                (root / 'logs' / ('FAILED_%s.txt' % u.name)).write_text(tb)
        d = u.parent.parent.parent / dest; d.mkdir(exist_ok=True)
        os.rename(u, d / u.name)
        wlog(**rec); n += 1
    wlog(event='exit', units=n, peak_gib=mem())


def cmd_requeue(a):
    import subprocess
    live = subprocess.run(['squeue', '--me', '-h', '-o', '%i'], capture_output=True, text=True).stdout.split()
    cl = Path(a.root) / 'queue' / 'pr3' / 'claimed'; n = 0
    if cl.exists():
        for tagdir in cl.iterdir():
            if tagdir.name.split('_')[0] in live:
                continue
            for f in tagdir.iterdir():
                os.rename(f, Path(a.root) / 'queue' / 'pr3' / 'todo' / f.name); n += 1
    print('requeued', n)


def cmd_check(a):
    """smoke checks on the named units' npz files"""
    ok = True

    def chk(c, msg):
        nonlocal ok
        print(('PASS ' if c else 'FAIL ') + msg); ok = ok and bool(c)
    for un in a.units.split(','):
        p = int(un.split('_')[1][1:]); sc = 'bowling__train__' + un.split('_s0_')[1].replace('.json', '')
        f = Path(a.feats) / ('p%d' % p) / (sc + '.npz')
        chk(f.exists(), '%s: %s exists' % (un, f))
        if not f.exists():
            continue
        z = np.load(f)
        X = z['feats']; nobj = len(z['objects'])
        D = 64 if a.dry else 1536
        chk(X.shape == (nobj, 3, 3, 2, D) and X.dtype == np.float16, '%s: feats shape %s (want (%d,3,3,2,%d) float16)' % (un, X.shape, nobj, D))
        want_obj = truth_objects(p)[sc.replace('__', '/')]
        chk(list(z['objects']) == want_obj, '%s: objects = truth objects (%d)' % (un, nobj))
        fin = np.isfinite(X.astype(np.float32)).reshape(nobj, -1).all(1)
        chk(fin[z['fallback'] < 3].all(), '%s: finite features for every object with a mask (%d of %d; no-mask objects %d)' % (
            un, int(fin.sum()), nobj, int((z['fallback'] == 3).sum())))
        n_st = 2 if a.dry else 30
        chk(len(z['timesteps']) == 2 * n_st, '%s: %d transformer calls (2 x %d steps, CFG)' % (un, len(z['timesteps']), n_st))
        chk(list(z['depths']) == ([0, 2, 3] if a.dry else [5, 15, 25]) and list(z['steps']) == ([0, 1, 1] if a.dry else [0, 15, 29]),
            '%s: depths %s steps %s' % (un, list(z['depths']), list(z['steps'])))
        T = int(z['grid'][0]); lf = list(z['latent_frames'])
        chk(0 <= lf[0] <= lf[1] < T and (a.dry or tuple(z['grid'][1:]) == (30, 52)), '%s: grid %s latent frames look/return %s' % (un, list(z['grid']), lf))
        if not a.dry:
            v = X.astype(np.float32)
            chk(np.abs(v[:, :, 0] - v[:, :, 2]).mean() > 0 and np.abs(v[:, 0] - v[:, 2]).mean() > 0, '%s: steps and depths differ' % un)
        if a.base_clips:                                    # same inputs as the base row: the read-out frame should match closely
            from PIL import Image
            mine = Path(a.clips) / ('p%d' % p) / sc / 'seed0' / 'readout_frame.png'
            base = Path(a.base_clips) / ('p%d' % p) / sc / 'seed0' / 'readout_frame.png'
            if mine.exists() and base.exists():
                M_ = np.array(Image.open(mine)).astype(int)
                d = {k: float(np.abs(M_ - np.array(Image.open(str(base).replace('seed0', 'seed%d' % k))).astype(int)).mean())
                     for k in range(4) if os.path.exists(str(base).replace('seed0', 'seed%d' % k))}
                print('INFO %s: read-out frame vs base row seeds: mean abs diff %s (seed 0 = same noise; base seeds differ by 4.8-6.6 '
                      'from each other on this scene)' % (un, {k: round(v, 3) for k, v in d.items()}))
                chk(all(d[0] < v for k, v in d.items() if k), '%s: read-out frame closer to base seed 0 than to seeds 1-3' % un)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    for c in ('units', 'specs', 'geom', 'requeue'):
        x = sp.add_parser(c); x.add_argument('--root', default=RUN)
        if c == 'geom':
            x.add_argument('--out', default='')
    m = sp.add_parser('maskgrid'); m.add_argument('--png', default=PR3 + '/check_mask_grid.png')
    m.add_argument('--scenes', default='bowling/train/scene_00001,bowling/train/scene_00003,bowling/train/scene_00005')
    sp.add_parser('hookcheck')
    w = sp.add_parser('worker'); w.add_argument('--root', default=RUN); w.add_argument('--feats', default=PR3 + '/feats')
    w.add_argument('--clips', default=PR3 + '/clips'); w.add_argument('--tag', required=True); w.add_argument('--dry', action='store_true')
    w.add_argument('--hard-end', type=float, default=0); w.add_argument('--deadline', type=float, default=0); w.add_argument('--max-units', type=int, default=0)
    k = sp.add_parser('check'); k.add_argument('--feats', required=True); k.add_argument('--units', required=True)
    k.add_argument('--clips', default=''); k.add_argument('--base-clips', default=''); k.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    r = dict(units=cmd_units, specs=cmd_specs, geom=cmd_geom, maskgrid=cmd_maskgrid, hookcheck=cmd_hookcheck, worker=cmd_worker,
             requeue=cmd_requeue, check=cmd_check)[a.cmd](a)
    sys.exit(r or 0)


if __name__ == '__main__':
    main()
