"""Method d (methods/d_lora.md): LoRA fine-tune of Wan2.1-VACE-1.3B for out-of-view continuation, in the exact inference format of
e3_curve.py (832x480 canvas, camera frame centred, grey side bands masked; the last <= 21 model frames (16 fps, resampled from the
real 15 fps) given as VACE context, the rest masked; fixed prompt). Flow-matching loss (velocity = noise - x0) on the central
latent columns (the side bands have no real target), all latent frames.

    torchrun --nproc_per_node 4 train_lora.py --heldout 0 --out DIR [--steps 1500] [--hard-end EPOCH] [--dry]
    python train_lora.py --list --heldout 0          (login node: print the training-sample list summary; no GPU)

TRAIN only: recordings of the 177-recording fold file whose fold != heldout; every camera; look ends every 2 real frames.
The held-out fold and TEST never enter (guard: asserts on the scene list, written to DIR/train_scenes.txt).
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

B = '/pscratch/sd/b/bobby/rfr_b'
sys.path.insert(0, B + '/deps/code/released-from-rest/results/render_test/e3')
import e3_vace_continue as E  # noqa: E402  (MODEL_ID, PROMPT, NEG, FPS_MODEL, KEEP, RAW, build)

FOLDS = B + '/data/gs_physics/roles/folds_by_layout_177_minimal.json'
FPS_REAL = 15.0
NMAX = 81
H, W = 480, 832


def scenes_for(heldout):
    f = json.load(open(FOLDS))['fold']
    tr = sorted(s for s, v in f.items() if int(v) != heldout)
    ho = sorted(s for s, v in f.items() if int(v) == heldout)
    assert all('/train/' in s for s in tr) and not set(tr) & set(ho)
    return tr, ho


def samples(scenes, rng):
    """(scene, cam, look_end, n_frames) candidates: look end every 2 real frames from frame 3 to last - 6; n_frames drawn from the
    e3 clip-length rule for a gap of 9-40 real frames (the dev gaps), capped by the frames left and by NMAX."""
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
    """real frame indices (model frames) for context (<= KEEP, ending at look end) and continuation of `gap` real frames."""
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
    return ctx, cont, n


def load_imgs(s, cam, idx):
    d = E.RAW / s.split('/')[0] / s.split('/')[-1] / cam / 'rgb'
    return [np.array(Image.open(d / ('%05d.jpg' % i)))[..., :3] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--heldout', type=int, required=True); ap.add_argument('--out', default='')
    ap.add_argument('--steps', type=int, default=1500); ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--hard-end', type=float, default=0)
    ap.add_argument('--list', action='store_true'); ap.add_argument('--dry', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    tr, ho = scenes_for(a.heldout)
    rng = random.Random(a.seed)
    cand = samples(tr, rng)
    if a.list:
        print('train scenes', len(tr), 'held-out', len(ho), 'candidates', len(cand)); return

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
        (out / 'config.json').write_text(json.dumps(vars(a), indent=1))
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
        vae.to(torch.bfloat16)                                    # amendment A2: training targets encoded in bf16 (speed); inference VAE unchanged (fp32)
    tf = pipe.transformer.to(dev)
    n_vace = len(tf.config.vace_layers)
    tf.requires_grad_(False)
    tf.enable_gradient_checkpointing()
    torch.manual_seed(a.seed)                                     # identical LoRA init on every rank (lora_A is random)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights=True, target_modules=['to_q', 'to_k', 'to_v', 'to_out.0'])
    tf = get_peft_model(tf, cfg)
    params = [p for p in tf.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    n_tr = sum(p.numel() for p in params)
    if rank == 0:
        L(event='lora', trainable=n_tr, scenes=len(tr), candidates=len(cand))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    shift = 3.0
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, 16, 1, 1, 1)
    istd = 1.0 / torch.tensor(vae.config.latents_std, device=dev).view(1, 16, 1, 1, 1)
    x0col = (W - 640) // 2 if W >= 640 else 0
    c0, c1 = (x0col // 8, (x0col + 640) // 8) if W >= 640 else (0, W // 8)      # central latent columns
    react_cache = {}
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    srng = random.Random(a.seed * 100 + rank)
    my = cand[rank::world]
    step, k, t_start = 0, 0, time.time()
    def csum():
        return float(sum(p.detach().double().sum() for p in params))
    L(event='init_checksum', rank=rank, checksum=csum())
    while step < a.steps:
        stop = torch.tensor([1.0 if (a.hard_end and time.time() > a.hard_end) else 0.0], device=dev)
        if world > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)               # collective stop: every rank leaves at the same step
        if stop.item() > 0:
            L(event='hard_end', step=step); break
        cf = None
        while cf is None:                                          # local retry: no collective call in between (all ranks stay in step)
            s, cam, le, nf = my[k % len(my)]; k += 1
            gap = srng.randint(9, 40)
            cf = clip_frames(s, cam, le, nf, gap if not a.dry else 4)
        ctx, cont, n = cf
        assert s not in ho and '/train/' in s
        imgs = load_imgs(s, cam, ctx + cont)
        full, _, _ = E.build(imgs, n, H, W)                      # all n frames real (target)
        cvid, cmsk, _ = E.build(imgs[:len(ctx)], n, H, W)        # inference input: context only, rest grey + mask
        vdt = vae.dtype
        to_t = lambda fr: torch.from_numpy(np.stack([np.array(f) for f in fr])).to(dev).float()
        with torch.no_grad():
            v_full = to_t(full).permute(3, 0, 1, 2)[None] / 127.5 - 1          # 1,3,n,H,W
            v_c = to_t(cvid).permute(3, 0, 1, 2)[None] / 127.5 - 1
            m_c = (to_t(cmsk)[None, None] / 255.0 > 0.5).float()               # 1,1,n,H,W
            x0 = (vae.encode(v_full.to(vdt)).latent_dist.mode().float() - mean) * istd
            inactive = (vae.encode((v_c * (1 - m_c)).to(vdt)).latent_dist.mode().float() - mean) * istd
            key = (n, len(ctx))
            if key not in react_cache:
                react_cache[key] = (vae.encode((v_c * m_c).to(vdt)).latent_dist.mode().float() - mean) * istd
            reactive = react_cache[key]
            mlat = pipe.prepare_masks(m_c, [[]], None)                 # [[]] = no reference image, as the pipeline call passes it
            cond = torch.cat([inactive, reactive, mlat], dim=1).to(torch.bfloat16)
            u = torch.rand((), generator=g, device=dev)
            sig = shift * u / (1 + (shift - 1) * u)
            eps = torch.randn(x0.shape, generator=g, device=dev)
            xt = ((1 - sig) * x0 + sig * eps).to(torch.bfloat16)
            tgt = (eps - x0)
        xt.requires_grad_(True)                                   # so checkpointed blocks always build a graph to the LoRA weights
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
        L(event='step', step=step, loss=float(loss), sigma=float(sig), n=n, ctx=len(ctx), scene=s, cam=cam, le=le,
          sec=time.time() - t_start, mem=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0.0)
        if rank == 0 and (step % 250 == 0 or step == a.steps):
            tf.save_pretrained(str(out / ('step%05d' % step)))
    if rank == 0:
        tf.save_pretrained(str(out / 'final'))
        (out / 'FINISHED').write_text(json.dumps(dict(steps=step, seconds=time.time() - t_start)))
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
