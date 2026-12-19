"""State-conditioned render-LoRA, END-STATE GOAL conditioning (methods/sys_renderlora.md; decision.md C7). Fork of train_lora.py
(unchanged there). The ONLY change of the conditioning: in the VACE control video, the STATE PICTURE of the state at the return
frame (a plain projected render of the object poses, 640x480, objects on black; same size and placement as a real frame) is held
on the 4 model frames ending at the read-out frame (ret-3 .. ret); every other unseen frame stays GREY as in train_lora.py; the
mask stays 1 on every unseen frame (the picture enters as VACE "reactive" content). Loss, LoRA, sampling, DDP: as train_lora.py.

Training window -> return frame: train_lora.py draws an explicit gap (9..40 real frames) per window; the window's return frame is
t_ret = look_end + gap (real), its model frame ret = len(ctx) - 1 + round(gap * 16 / 15) (the e3 ret_model rule); the picture is
the GROUND-TRUTH state picture at t_ret. A window whose t_ret is past the recording's last frame is not drawn (as before, the
continuation must exist); a window whose picture is missing is SKIPPED and counted (event 'skip' for the first 20 per rank,
'skipped'/'skipped_unique' in every step record and in FINISHED); a full pass of consecutive skips on one rank stops the run.

    torchrun --nproc_per_node 4 sys_train.py --heldout 0 [--state-root ROOT] --out DIR [--steps 1500] [--hard-end EPOCH]
             [--scenes-file F] [--dry] [--allow-test-states]
    python sys_train.py --list --heldout 0 [--state-root ROOT] [--scenes-file F] [--dry]   (login node: candidates, coverage)
Pictures: ROOT/<scene with / -> __>/<camera>/<real frame index %05d>.png; ROOT default oov2/sys/states/GT.
ROOT/TEST_ONLY (written by sys_fake_states.py) is refused unless --dry or --allow-test-states (smoke only).
Shared helpers used by sys_infer.py: state_path, ret_model, hold_frames, load_picture, build_endstate, check_state_root.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

B = '/pscratch/sd/b/bobby/rfr_b'
sys.path.insert(0, B + '/deps/code/released-from-rest/results/render_test/e3')
import e3_vace_continue as E  # noqa: E402  (MODEL_ID, PROMPT, NEG, FPS_MODEL, KEEP, RAW, build)

FOLDS = B + '/data/gs_physics/roles/folds_by_layout_177_minimal.json'
GT_ROOT = B + '/oov2/sys/states/GT'
FPS_REAL = 15.0
NMAX = 81
H, W = 480, 832
SW, SH = 640, 480                       # state picture size (= real camera frame)
HOLD = 4                                # model frames carrying the picture: ret-3 .. ret


# ---------------------------------------------------------------- state-picture interface (shared with sys_infer.py)
class MissingState(Exception):
    pass


def state_path(root, scene, cam, idx):
    return Path(root) / scene.replace('/', '__') / cam / ('%05d.png' % idx)


def ret_model(n_ctx, gap):
    """model frame nearest the return frame (e3_curve.generate_clip's ret_model): last look frame + gap at 16/15."""
    return n_ctx - 1 + int(round(gap * E.FPS_MODEL / FPS_REAL))


def hold_frames(n_ctx, ret, n):
    """model frames that carry the picture: ret-3 .. ret, never a look frame, never past the clip."""
    ret = min(ret, n - 1)
    return list(range(max(n_ctx, ret - HOLD + 1), ret + 1))


def check_state_root(root, dry, allow_test):
    if root and (Path(root) / 'TEST_ONLY').exists() and not (dry or allow_test):
        raise RuntimeError('state root %s is a TEST ONLY stand-in (sys_fake_states.py); refused outside --dry / smoke' % root)


def load_picture(root, scene, cam, idx):
    p = state_path(root, scene, cam, idx)
    if not p.exists():
        raise MissingState('state picture missing: %s' % p)
    a = np.array(Image.open(p).convert('RGB'))
    if a.shape != (SH, SW, 3):
        raise ValueError('state picture %s has shape %s, expected %s' % (p, a.shape, (SH, SW, 3)))
    return a


def build_endstate(ctx_imgs, pic, n, H_, W_, ret):
    """control video and mask: E.build(context) (grey after the look, mask 1 there); if pic is not None it is placed like a real
    frame (E.build of the picture alone) on hold_frames(len(ctx), ret, n). pic None -> exactly E.build (plain grey control)."""
    vid, msk, x0 = E.build(list(ctx_imgs), n, H_, W_)
    hf = []
    if pic is not None:
        placed = E.build([pic], 1, H_, W_)[0][0]
        hf = hold_frames(len(ctx_imgs), ret, n)
        for i in hf:
            vid[i] = placed.copy()
    return vid, msk, x0, hf


# ---------------------------------------------------------------- training data (as train_lora.py)
def scenes_for(heldout, scenes_file=''):
    f = json.load(open(FOLDS))['fold']
    tr = sorted(s for s, v in f.items() if int(v) != heldout)
    ho = sorted(s for s, v in f.items() if int(v) == heldout)
    assert all('/train/' in s for s in tr) and not set(tr) & set(ho)
    if scenes_file:
        sub = sorted({l.strip() for l in open(scenes_file) if l.strip()})
        assert set(sub) <= set(tr) and not set(sub) & set(ho), 'scenes file outside the training list of this held-out fold'
        tr = sub
    return tr, ho


def samples(scenes, rng):
    out = []
    for s in scenes:
        d = E.RAW / s.split('/')[0] / s.split('/')[-1]
        for cam in sorted(x.name for x in d.iterdir() if (x / 'rgb').is_dir()):
            nf = len(list((d / cam / 'rgb').glob('*.jpg')))
            for le in range(3, nf - 6, 2):
                out.append((s, cam, le, nf))
    rng.shuffle(out)
    return out


def clip_frames(s, cam, le, nf, gap):
    ks = np.arange(E.KEEP)[::-1]
    ctx = [int(round(le - k * FPS_REAL / E.FPS_MODEL)) for k in ks]
    ctx = [i for i in ctx if i >= 0]
    n = E.KEEP + int(np.ceil(gap * E.FPS_MODEL / FPS_REAL)); n += (-(n - 1)) % 4
    n = min(n, NMAX)
    m = n - len(ctx)
    if m <= 0:
        return None
    cont = [int(round(le + (j + 1) * FPS_REAL / E.FPS_MODEL)) for j in range(m)]
    if cont[-1] > nf - 1:
        return None
    t_ret, ret = le + gap, ret_model(len(ctx), gap)          # the window's return frame (real) and its model frame
    if t_ret > nf - 1 or ret > n - 1:
        return None
    return ctx, cont, n, t_ret, ret


def load_imgs(s, cam, idx):
    d = E.RAW / s.split('/')[0] / s.split('/')[-1] / cam / 'rgb'
    return [np.array(Image.open(d / ('%05d.jpg' % i)))[..., :3] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heldout', type=int, required=True); ap.add_argument('--out', default='')
    ap.add_argument('--state-root', default=GT_ROOT); ap.add_argument('--scenes-file', default='')
    ap.add_argument('--allow-test-states', action='store_true', help='smoke only: accept a TEST_ONLY stand-in root on GPU')
    ap.add_argument('--steps', type=int, default=1500); ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--hard-end', type=float, default=0)
    ap.add_argument('--list', action='store_true'); ap.add_argument('--dry', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    check_state_root(a.state_root, a.dry, a.allow_test_states)
    tr, ho = scenes_for(a.heldout, a.scenes_file)
    rng = random.Random(a.seed)
    cand = samples(tr, rng)
    if a.list:
        cov = {}
        for s in tr:
            d = Path(a.state_root) / s.replace('/', '__')
            cov[s] = sorted(x.name for x in d.iterdir()) if d.is_dir() else []
        print('train scenes', len(tr), 'held-out', len(ho), 'candidates', len(cand),
              'scenes with a state dir', sum(1 for v in cov.values() if v), 'camera dirs', sum(len(v) for v in cov.values()))
        return

    import torch, torch.distributed as dist
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from peft import LoraConfig, get_peft_model
    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl'); rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    global H, W, NMAX
    if a.dry:
        dev = torch.device('cpu'); H, W, NMAX = 96, 160, 17
    else:
        lr_ = int(os.environ.get('LOCAL_RANK', 0)); torch.cuda.set_device(lr_); dev = torch.device('cuda', lr_)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (out / 'train_scenes.txt').write_text('\n'.join(tr) + '\n')
        (out / 'config.json').write_text(json.dumps(dict(vars(a), test_only_states=(Path(a.state_root) / 'TEST_ONLY').exists()), indent=1))
    log = open(out / ('train_rank%d.jsonl' % rank), 'a')
    def L(**kw):
        log.write(json.dumps(dict(t=time.time(), **kw)) + '\n'); log.flush()

    if a.dry:
        pipe = E.tiny_pipe(); vae = pipe.vae; pipe.transformer.to(torch.bfloat16)
        pe = torch.randn(1, 16, 32, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    else:
        vae = AutoencoderKLWan.from_pretrained(E.MODEL_ID, subfolder='vae', torch_dtype=torch.float32)
        pipe = WanVACEPipeline.from_pretrained(E.MODEL_ID, vae=vae, torch_dtype=torch.bfloat16)
        pipe.text_encoder.to(dev); pipe.vae.to(dev)
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(prompt=E.PROMPT, negative_prompt=None, do_classifier_free_guidance=False, device=dev)
        pe = pe.to(torch.bfloat16)
        pipe.text_encoder.to('cpu'); del pipe.text_encoder; torch.cuda.empty_cache()
    if not a.dry:
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        vae.to(torch.bfloat16)                                    # as train_lora.py (amendment A2)
    tf = pipe.transformer.to(dev)
    n_vace = len(tf.config.vace_layers)
    tf.requires_grad_(False)
    tf.enable_gradient_checkpointing()
    torch.manual_seed(a.seed)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights=True, target_modules=['to_q', 'to_k', 'to_v', 'to_out.0'])
    tf = get_peft_model(tf, cfg)
    params = [p for p in tf.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    n_tr = sum(p.numel() for p in params)
    if rank == 0:
        L(event='lora', trainable=n_tr, scenes=len(tr), candidates=len(cand), state_root=a.state_root)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    shift = 3.0
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, 16, 1, 1, 1)
    istd = 1.0 / torch.tensor(vae.config.latents_std, device=dev).view(1, 16, 1, 1, 1)
    x0col = (W - 640) // 2 if W >= 640 else 0
    c0, c1 = (x0col // 8, (x0col + 640) // 8) if W >= 640 else (0, W // 8)      # central latent columns
    # NOTE: no reactive-latent cache (train_lora.py caches it because grey content is constant; state content is not)
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    srng = random.Random(a.seed * 100 + rank)
    my = cand[rank::world]
    step, k, t_start = 0, 0, time.time()
    skipped, skipped_unique, consec = 0, set(), 0
    def csum():
        return float(sum(p.detach().double().sum() for p in params))
    L(event='init_checksum', rank=rank, checksum=csum())
    while step < a.steps:
        stop = torch.tensor([1.0 if (a.hard_end and time.time() > a.hard_end) else 0.0], device=dev)
        if world > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item() > 0:
            L(event='hard_end', step=step); break
        cf = None
        while cf is None:                                          # local retry: no collective call in between (all ranks stay in step)
            s, cam, le, nf = my[k % len(my)]; k += 1
            gap = srng.randint(9, 40)
            cf = clip_frames(s, cam, le, nf, gap if not a.dry else 4)
            if cf is None:
                continue
            miss = not state_path(a.state_root, s, cam, cf[3]).exists()
            if miss:
                skipped += 1; skipped_unique.add((s, cam, le)); consec += 1
                if skipped <= 20:
                    L(event='skip', rank=rank, scene=s, cam=cam, le=le, t_ret=cf[3], missing=str(state_path(a.state_root, s, cam, cf[3])))
                if consec > len(my):
                    L(event='abort_no_states', rank=rank, skipped=skipped)
                    raise RuntimeError('rank %d: %d consecutive windows without a state picture (> %d candidates): wrong --state-root?'
                                       % (rank, consec, len(my)))
                cf = None
                continue
            consec = 0
        ctx, cont, n, t_ret, ret = cf
        assert s not in ho and '/train/' in s
        imgs = load_imgs(s, cam, ctx + cont)
        pic = load_picture(a.state_root, s, cam, t_ret)          # ground-truth state picture at the return frame
        full, _, _ = E.build(imgs, n, H, W)                      # all n frames real (target)
        cvid, cmsk, _, hf = build_endstate(imgs[:len(ctx)], pic, n, H, W, ret)   # grey after the look + picture on ret-3..ret
        vdt = vae.dtype
        to_t = lambda fr: torch.from_numpy(np.stack([np.array(f) for f in fr])).to(dev).float()
        with torch.no_grad():
            v_full = to_t(full).permute(3, 0, 1, 2)[None] / 127.5 - 1
            v_c = to_t(cvid).permute(3, 0, 1, 2)[None] / 127.5 - 1
            m_c = (to_t(cmsk)[None, None] / 255.0 > 0.5).float()
            x0 = (vae.encode(v_full.to(vdt)).latent_dist.mode().float() - mean) * istd
            inactive = (vae.encode((v_c * (1 - m_c)).to(vdt)).latent_dist.mode().float() - mean) * istd
            reactive = (vae.encode((v_c * m_c).to(vdt)).latent_dist.mode().float() - mean) * istd
            mlat = pipe.prepare_masks(m_c, [[]], None)
            cond = torch.cat([inactive, reactive, mlat], dim=1).to(torch.bfloat16)
            u = torch.rand((), generator=g, device=dev)
            sig = shift * u / (1 + (shift - 1) * u)
            eps = torch.randn(x0.shape, generator=g, device=dev)
            xt = ((1 - sig) * x0 + sig * eps).to(torch.bfloat16)
            tgt = (eps - x0)
        xt.requires_grad_(True)
        pred = tf(hidden_states=xt, timestep=(sig * 1000).expand(1), encoder_hidden_states=pe, control_hidden_states=cond,
                  control_hidden_states_scale=torch.ones(n_vace, device=dev, dtype=torch.bfloat16), return_dict=False)[0]
        loss = ((pred.float() - tgt)[..., c0:c1] ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if world > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad); p.grad /= world
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); step += 1
        if step in (1, 20, 100) or step % 500 == 0:
            L(event='checksum', rank=rank, step=step, checksum=csum())
        L(event='step', step=step, loss=float(loss), sigma=float(sig), n=n, ctx=len(ctx), scene=s, cam=cam, le=le, t_ret=t_ret, ret=ret, hold=hf,
          skipped=skipped, skipped_unique=len(skipped_unique),
          sec=time.time() - t_start, mem=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0.0)
        if rank == 0 and (step % 250 == 0 or step == a.steps):
            tf.save_pretrained(str(out / ('step%05d' % step)))
    L(event='end', rank=rank, steps=step, skipped=skipped, skipped_unique=len(skipped_unique))
    if rank == 0:
        tf.save_pretrained(str(out / 'final'))                      # saved before any further collective call
    sk = torch.tensor([float(skipped), float(len(skipped_unique))], device=dev)
    if world > 1:
        dist.all_reduce(sk)
    if rank == 0:
        (out / 'FINISHED').write_text(json.dumps(dict(steps=step, seconds=time.time() - t_start, skipped_windows=int(sk[0]),
                                                      skipped_unique_windows_sum_over_ranks=int(sk[1]), state_root=a.state_root)))
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
