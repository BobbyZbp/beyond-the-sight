"""T2b of the "Does it overfit?" tests (overfit/STEP1_DESIGN.md): flow-matching loss of a LoRA adapter and of the base VACE-1.3B on
the SAME windows with the SAME noise, at a fixed sigma grid, on windows from the adapter's training recordings and from its
held-out recordings. Forward passes only; nothing is trained or changed. Session B, 2026-12-12.

    python ovf_loss.py worker --queue DIR/queue/loss --out DIR/loss [--dry]      (claims loss units by atomic rename)
    python ovf_loss.py units --queue DIR/queue/loss                                (stages the 5 full-adapter units)
Unit: {"name", "adapter", "train_scenes": [...], "heldout_scenes": [...], "n_windows": 100, "seed": K}
Output: DIR/loss/<name>.json with per-window losses (adapter and base) at sigmas 0.1, 0.3, 0.5, 0.7, 0.9.
Same input format, loss and central-column restriction as train_lora.py (imported from it).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora as TL  # noqa: E402  (samples, clip_frames, load_imgs, E = e3_vace_continue, FOLDS)

SIGMAS = (0.1, 0.3, 0.5, 0.7, 0.9)
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def windows(scenes, n, seed):
    rng = random.Random(seed)
    cand = TL.samples(sorted(scenes), rng)
    out = []
    srng = random.Random(seed + 1)
    for (s, cam, le, nf) in cand:
        cf = TL.clip_frames(s, cam, le, nf, srng.randint(9, 40))
        if cf is not None:
            out.append((s, cam, le, nf, cf))
        if len(out) == n:
            break
    return out


def cmd_units(a):
    fold = json.load(open(TL.FOLDS))['fold']
    q = Path(a.queue) / 'todo'; q.mkdir(parents=True, exist_ok=True)
    for K in range(5):
        tr = open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split()
        ho = sorted(s for s, v in fold.items() if int(v) == K)
        assert not set(tr) & set(ho)
        u = dict(name='T2B_f%d' % K, adapter=OO + '/jobs/run_lora/f%d/adapter/final' % K, train_scenes=tr, heldout_scenes=ho,
                 n_windows=100, seed=K)
        f = q / ('10_t2b_f%d.json' % K)
        if not f.exists():
            f.write_text(json.dumps(u))
    print('staged', len(list(q.glob('*.json'))), 'loss units in', q)


def claim(qdir, tag):
    todo = Path(qdir) / 'todo'; cl = Path(qdir) / 'claimed' / tag; cl.mkdir(parents=True, exist_ok=True)
    for f in sorted(todo.glob('*.json')):
        try:
            os.rename(f, cl / f.name); return cl / f.name
        except OSError:
            continue
    return None


def run_unit(u, out, dry, log):
    import torch
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    E = TL.E
    if dry:
        dev = torch.device('cpu'); H, W, NMAX = 96, 160, 17
        pipe = E.tiny_pipe(); vae = pipe.vae
        pe = torch.randn(1, 16, 32, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
        base = pipe.transformer.to(torch.bfloat16)
        import copy
        lora = copy.deepcopy(base)                      # dry: no adapter for the tiny model; checks the code path only
    else:
        dev = torch.device('cuda'); H, W, NMAX = 480, 832, 81
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True   # as train_lora.py
        vae = AutoencoderKLWan.from_pretrained(E.MODEL_ID, subfolder='vae', torch_dtype=torch.float32)
        pipe = WanVACEPipeline.from_pretrained(E.MODEL_ID, vae=vae, torch_dtype=torch.bfloat16)
        pipe.text_encoder.to(dev); vae.to(dev)
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(prompt=E.PROMPT, negative_prompt=None, do_classifier_free_guidance=False, device=dev)
        pe = pe.to(torch.bfloat16); pipe.text_encoder.to('cpu'); del pipe.text_encoder; torch.cuda.empty_cache()
        vae.to(torch.bfloat16)                          # as train_lora.py (amendment A2): targets encoded in bf16
        import copy
        from peft import PeftModel                      # as ovf_curve.load_pipe: adapter merged into a copy of the pipeline's transformer
        lora = PeftModel.from_pretrained(copy.deepcopy(pipe.transformer), u['adapter']).merge_and_unload().to(dev)
        base = pipe.transformer.to(dev)                 # untouched (checked on CPU 2026-12-12: merge changes only the copy)
    base.eval(); lora.eval()
    n_vace = len(base.config.vace_layers)
    mean = torch.tensor(vae.config.latents_mean, device=dev).view(1, 16, 1, 1, 1)
    istd = 1.0 / torch.tensor(vae.config.latents_std, device=dev).view(1, 16, 1, 1, 1)
    x0col = (W - 640) // 2 if W >= 640 else 0
    c0, c1 = (x0col // 8, (x0col + 640) // 8) if W >= 640 else (0, W // 8)
    res = dict(unit=u['name'], adapter=u['adapter'], sigmas=SIGMAS, dry=dry, windows=[])
    for split in ('train', 'heldout'):
        scenes = u['train_scenes'] if split == 'train' else u['heldout_scenes']
        ws = windows(scenes, u['n_windows'] if not dry else 2, u['seed'] * 10 + (0 if split == 'train' else 1))
        for wi, (s, cam, le, nf, cf) in enumerate(ws):
            ctx, cont, n = cf
            if dry:
                ctx, cont = ctx[-3:], cont[:2]; n = len(ctx) + len(cont); n += (-(n - 1)) % 4
                cont = cont + [cont[-1]] * (n - len(ctx) - len(cont))
            imgs = TL.load_imgs(s, cam, ctx + cont)
            full, _, _ = E.build(imgs, n, H, W)
            cvid, cmsk, _ = E.build(imgs[:len(ctx)], n, H, W)
            to_t = lambda fr: torch.from_numpy(np.stack([np.array(f) for f in fr])).to(dev).float()
            g = torch.Generator(device=dev).manual_seed(100000 * u['seed'] + 1000 * (split == 'heldout') + wi)
            rec = dict(split=split, scene=s, cam=cam, le=le, n=n, ctx=len(ctx), lora=[], base=[])
            with torch.no_grad():
                vdt = vae.dtype
                v_full = to_t(full).permute(3, 0, 1, 2)[None] / 127.5 - 1
                v_c = to_t(cvid).permute(3, 0, 1, 2)[None] / 127.5 - 1
                m_c = (to_t(cmsk)[None, None] / 255.0 > 0.5).float()
                x0 = (vae.encode(v_full.to(vdt)).latent_dist.mode().float() - mean) * istd
                inactive = (vae.encode((v_c * (1 - m_c)).to(vdt)).latent_dist.mode().float() - mean) * istd
                reactive = (vae.encode((v_c * m_c).to(vdt)).latent_dist.mode().float() - mean) * istd
                mlat = pipe.prepare_masks(m_c, [[]], None)
                cond = torch.cat([inactive, reactive, mlat], dim=1).to(torch.bfloat16)
                for sig in SIGMAS:
                    eps = torch.randn(x0.shape, generator=g, device=dev)
                    xt = ((1 - sig) * x0 + sig * eps).to(torch.bfloat16); tgt = eps - x0
                    for name, tf in (('lora', lora), ('base', base)):
                        pred = tf(hidden_states=xt, timestep=torch.full((1,), sig * 1000, device=dev), encoder_hidden_states=pe,
                                  control_hidden_states=cond, control_hidden_states_scale=torch.ones(n_vace, device=dev, dtype=torch.bfloat16),
                                  return_dict=False)[0]
                        rec[name].append(float(((pred.float() - tgt)[..., c0:c1] ** 2).mean()))
            res['windows'].append(rec)
            log(event='window', unit=u['name'], split=split, i=wi, lora=rec['lora'], base=rec['base'])
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (u['name'] + '.json.tmp'); tmp.write_text(json.dumps(res)); os.rename(tmp, out / (u['name'] + '.json'))


def cmd_worker(a):
    tag = a.tag
    lg = Path(a.out) / ('loss_worker_%s.jsonl' % tag); lg.parent.mkdir(parents=True, exist_ok=True)
    def log(**kw):
        with open(lg, 'a') as f:
            f.write(json.dumps(dict(t=time.time(), **kw)) + '\n')
    while True:
        if a.deadline and time.time() > a.deadline:
            log(event='deadline'); break
        c = claim(a.queue, tag)
        if c is None:
            break
        u = json.loads(c.read_text())
        t0 = time.time()
        try:
            run_unit(u, Path(a.out), a.dry, log)
            done = Path(a.queue) / 'done'; done.mkdir(exist_ok=True); os.rename(c, done / c.name)
            log(event='unit_done', unit=u['name'], seconds=time.time() - t0)
        except Exception as e:
            import traceback
            fl = Path(a.queue) / 'failed'; fl.mkdir(exist_ok=True); os.rename(c, fl / c.name)
            log(event='unit_failed', unit=u['name'], error=traceback.format_exc()[-2000:])
        if a.dry:
            break


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    w = sp.add_parser('worker'); w.add_argument('--queue', required=True); w.add_argument('--out', required=True)
    w.add_argument('--tag', default='local'); w.add_argument('--deadline', type=float, default=0); w.add_argument('--dry', action='store_true')
    un = sp.add_parser('units'); un.add_argument('--queue', required=True)
    a = ap.parse_args()
    {'worker': cmd_worker, 'units': cmd_units}[a.cmd](a)


if __name__ == '__main__':
    main()
