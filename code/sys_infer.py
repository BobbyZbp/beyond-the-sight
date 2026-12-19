"""State-conditioned render-LoRA, inference, END-STATE GOAL conditioning (methods/sys_renderlora.md; decision.md C7). Fork of the
e3_curve.py worker + read (e3_curve.py unchanged; its unit geometry, camera choice, claim-by-rename and requeue are imported).

Per clip: as e3_curve.generate_clip (camera A, look frames resampled 15 -> 16 fps, keep <= 21, n_frames from the clip's own gap,
30 steps, guidance 5, fixed prompt, read-out frame ret = model frame nearest t_return), except the control video: the STATE
PICTURE <state_root>/<scene __>/<camera A>/<t_return %05d>.png (640x480; one per recording, point and belief sample) is held on
model frames ret-3 .. ret (sys_train.build_endstate, the same code as training); every other unseen frame stays grey; mask
unchanged (1 on every unseen frame). Missing picture -> the unit is FAILED (never a grey fallback). "state_root": null -> the
plain grey control, identical to e3_curve's (the "no state conditioning" ablation; checked by `check`). Optional "lora" (a
sys_train.py adapter dir) is merged into the transformer (also in --dry, onto the tiny model).

    python sys_infer.py units --points 0,2,8 --samples 0,1,2,3 --state-root 'oov2/sys/states/ROW/p{point}/s{sample}' --row ROW
                              --queue RUN/queue/main (--fold K | --scenes-file F) [--lora ADAPTER] [--seed -1] [--order 0]
                              [--allow-test-states] [--needs F.json]          (--state-root none -> "state_root": null)
    python sys_infer.py worker --root RUN --out OUT --tag JOB_HOST_GPU [--dry] [--deadline EPOCH] [--hard-end EPOCH]
    python sys_infer.py requeue --root RUN
    python sys_infer.py read --point P --out OUT_<row> --dest FILE.json [--samples 0,1,2,3]
    python sys_infer.py check          (CPU: control-video checks, picture vs grey and null vs e3_curve, full and dry sizes)
    python sys_infer.py smokecheck --dir S [--steps 10 --clips 2 --failed 1]       (checks of jobs/sys_smoke.sh)
Output: <out>_<row>/p<point>/<scene __>/sample<k>_seed<s>/{clip.mp4, readout_frame.png, meta.json, FINISHED | FAILED}
"""
import argparse, gc, json, os, sys, time, traceback, socket
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_curve as C   # noqa: E402  (frozen; imported only: seen_items, clip_spec, real_frames, claim, cmd_requeue)
import sys_train as ST  # noqa: E402  (state_path, ret_model, hold_frames, load_picture, build_endstate, check_state_root)
E = C.E
OO = C.OO
FOLDS = ST.FOLDS
FPS_REAL = C.FPS_REAL


def load_pipe(dry, lora=None):
    import torch
    if dry:
        pipe, dev = E.tiny_pipe(), 'cpu'
    else:
        from diffusers import AutoencoderKLWan, WanVACEPipeline
        vae = AutoencoderKLWan.from_pretrained(E.MODEL_ID, subfolder='vae', torch_dtype=torch.float32)
        pipe = WanVACEPipeline.from_pretrained(E.MODEL_ID, vae=vae, torch_dtype=torch.bfloat16); dev = 'cuda'
    if lora:                                     # as e3_curve.load_pipe; in --dry onto the tiny transformer (dry-trained adapter)
        from peft import PeftModel
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, lora).merge_and_unload()
    return pipe.to(dev), dev


def control(spec, dry):
    """(cam, idx, vid, msk, x0, N, H, W, steps, ri, hold) of one unit: e3_curve.generate_clip's geometry; picture at t_return held
    on ret-3..ret when state_root is set, plain e3 grey control when it is null."""
    cam, idx, real = C.real_frames(spec)
    if spec.get('camera') and spec['camera'] != cam:
        raise ValueError('unit camera %s != camera A %s' % (spec['camera'], cam))
    ret = len(real) - 1 + int(round(spec['gap'] * E.FPS_MODEL / FPS_REAL))
    assert ret == ST.ret_model(len(real), spec['gap'])
    if dry:
        H, W, steps, N = 96, 160, 2, 17
        real = real[-5:]; ret = min(len(real) - 1 + 6, N - 1)
    else:
        H, W, steps, N = 480, 832, 30, spec['n_frames']
    ri = min(ret, N - 1)
    pic = None
    if spec.get('state_root') is not None:
        pic = ST.load_picture(spec['state_root'], spec['scene'], cam, spec['t_return'])   # MissingState -> FAILED, no clip
    vid, msk, x0, hold = ST.build_endstate(real, pic, N, H, W, ri)
    return cam, idx, vid, msk, x0, N, H, W, steps, ri, hold


def generate_clip(pipe, dev, spec, out_dir, dry):
    import torch
    t1 = time.time()
    seed = spec['seed']
    if 'state_root' not in spec:
        raise ValueError('unit has no "state_root" field (null = no state conditioning must be explicit)')
    ST.check_state_root(spec['state_root'], dry, spec.get('allow_test_states', False))
    cam, idx, vid, msk, x0, N, H, W, steps, ri, hold = control(spec, dry)
    kw = dict(video=vid, mask=msk, height=H, width=W, num_frames=N, num_inference_steps=steps, guidance_scale=5.0,
              generator=torch.Generator(device=dev).manual_seed(seed), output_type='np')
    if dry:
        g_ = torch.Generator().manual_seed(0)
        kw.update(prompt_embeds=torch.randn(1, 16, 32, generator=g_), negative_prompt_embeds=torch.randn(1, 16, 32, generator=g_))
    else:
        kw.update(prompt=E.PROMPT, negative_prompt=E.NEG)
    frames = pipe(**kw).frames[0]
    frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)
    import imageio
    w_ = imageio.get_writer(str(out_dir / 'clip.mp4'), fps=E.FPS_MODEL); [w_.append_data(f) for f in frames]; w_.close()
    rf = frames[ri][:, x0:x0 + 640] if W >= 640 else np.array(Image.fromarray(frames[ri]).resize((640, 480)))
    Image.fromarray(rf).save(out_dir / 'readout_frame.png')
    sec = time.time() - t1
    (out_dir / 'meta.json').write_text(json.dumps(dict(spec, camera=cam, real_frames_used=idx, state_picture_frame=spec['t_return'] if spec['state_root'] else None, hold_model_frames=hold,
                                                       readout_model_frame=int(ri), n_frames=N, fps_real=FPS_REAL, height=H, width=W,
                                                       steps=steps, prompt=E.PROMPT, dry=dry, model=E.MODEL_ID, clip_seconds=sec,
                                                       test_only_states=bool(spec['state_root']) and (Path(spec['state_root']) / 'TEST_ONLY').exists()), indent=1))
    (out_dir / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
    return sec


def out_dir_for(out, spec):
    return (Path(str(out) + '_' + spec['row']) / ('p%d' % spec['point']) / spec['scene'].replace('/', '__')
            / ('sample%d_seed%d' % (spec['sample'], spec['seed'])))


def cmd_worker(a):
    import torch
    root, out = Path(a.root), Path(a.out)
    log = root / 'logs' / ('worker_%s.jsonl' % a.tag); log.parent.mkdir(parents=True, exist_ok=True)
    def wlog(**kw):
        with open(log, 'a') as f:
            f.write(json.dumps(dict(t=time.time(), **kw)) + '\n')
    def load(lora):
        t0 = time.time(); pipe, dev = load_pipe(a.dry, lora)
        if dev == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        wlog(event='loaded', lora=lora, seconds=time.time() - t0, host=socket.gethostname(), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'))
        return pipe, dev
    pipe, dev, cur_lora = None, 'cpu', 'unset'
    mem = lambda: (torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0.0
    spf, times, n = 1.7, [], 0                      # s per model frame (1.3B, e3 smoke prior); updated from this worker's clips
    def fits(u):
        est = (np.mean(times) if times else spf) * u['n_frames'] * 1.2 + (240 if u.get('lora') != cur_lora else 0)
        return not a.hard_end or time.time() + est < a.hard_end
    while True:
        if (root / 'STOP').exists():
            break
        if a.deadline and time.time() > a.deadline:
            break
        u = None
        for qn in a.queues.split(','):
            u = C.claim(root, qn, a.tag, fits)
            if u is not None:
                break
        if u is None:
            break
        spec = json.loads(u.read_text())
        od = out_dir_for(out, spec); od.mkdir(parents=True, exist_ok=True)
        rec = dict(event='clip', unit=u.name, tag=a.tag, row=spec['row'], sample=spec['sample'])
        if (od / 'FINISHED').exists():
            rec.update(skipped=True)
        else:
            try:
                if spec.get('lora') != cur_lora:
                    pipe = None; cur_lora = 'unset'; gc.collect()          # a failed load leaves no half-loaded pipe behind
                    if dev == 'cuda':
                        torch.cuda.empty_cache()
                    pipe, dev = load(spec.get('lora')); cur_lora = spec.get('lora')
                sec = generate_clip(pipe, dev, spec, od, a.dry)
                if (od / 'FAILED').exists():
                    os.rename(od / 'FAILED', od / ('FAILED_before_%d' % int(time.time())))
                rec.update(seconds=sec, n_frames=spec['n_frames'], peak_gib=mem())
                times.append(sec / spec['n_frames'])
            except Exception:
                (od / 'FAILED').write_text(traceback.format_exc()); rec.update(failed=True, error=traceback.format_exc().strip().splitlines()[-1])
                if dev == 'cuda':
                    gc.collect(); torch.cuda.empty_cache()
        done = u.parent.parent.parent / 'done'; done.mkdir(exist_ok=True)
        os.rename(u, done / u.name)
        wlog(**rec); n += 1
    wlog(event='exit', clips=n, mean_seconds_per_frame=float(np.mean(times)) if times else None, peak_gib=mem())


def cmd_units(a):
    from rfr.gen3c_bridge import gs_cache as g
    fold = json.load(open(FOLDS))['fold']
    if a.scenes_file:
        scenes = sorted({l.strip() for l in open(a.scenes_file) if l.strip()})
    elif a.fold >= 0:
        scenes = sorted(s for s, v in fold.items() if int(v) == a.fold)
    else:
        raise SystemExit('give --fold or --scenes-file')
    assert all('/train/' in s for s in scenes), 'TRAIN recordings only'
    samples = [int(x) for x in a.samples.split(',')]
    sroot = None if a.state_root.lower() in ('none', 'null') else os.path.abspath(a.state_root)
    a.lora = os.path.abspath(a.lora) if a.lora else a.lora
    if sroot and len(samples) > 1 and '{sample}' not in sroot:
        raise SystemExit('several samples need a --state-root template with {sample}')
    if a.lora:                                  # never evaluate an adapter on a recording it was trained on
        trs = Path(a.lora).parent / 'train_scenes.txt'
        if trs.exists():
            bad = set(scenes) & {l.strip() for l in open(trs) if l.strip()}
            assert not bad, 'recordings in the adapter training list: %s' % sorted(bad)[:3]
        else:                                   # adapter not trained yet: sys_train.py --heldout K trains on fold != K only
            assert a.fold >= 0 and all(int(fold[s]) == a.fold for s in scenes), \
                'adapter %s has no train_scenes.txt yet: give --fold K (its held-out fold) and only fold-K recordings' % a.lora
    q = Path(a.queue) / 'todo'; q.mkdir(parents=True, exist_ok=True)
    needs, nu = {}, 0
    for p in [int(x) for x in a.points.split(',')]:
        dev_p = set(C.seen_items(p))
        if sroot and len(a.points.split(',')) > 1 and '{point}' not in sroot:
            raise SystemExit('several points need a --state-root template with {point}')
        for s in scenes:
            if s not in dev_p:
                continue
            spec = C.clip_spec(p, s)
            seq = g.Seq(s); cam = sorted(seq.cam_ids)[0]
            for k in samples:
                root = sroot.format(sample=k, point=p) if sroot else None
                if root:
                    needs.setdefault(root, []).append('%s|%s|%d' % (s, cam, spec['t_return']))
                u = dict(spec, sample=k, seed=k if a.seed < 0 else a.seed, state_root=root, row=a.row, camera=cam)
                if a.lora:
                    u['lora'] = a.lora
                if a.allow_test_states:
                    u['allow_test_states'] = True
                (q / ('%02d_%s_p%d_k%d_%s.json' % (a.order, a.row, p, k, s.split('/')[-1]))).write_text(json.dumps(u)); nu += 1
    if a.needs:
        json.dump(needs, open(a.needs, 'w'), indent=0)
    print('units', nu, 'in', q, '| state roots', len(needs))


def cmd_read(a):
    """CPU: p_k = share of the finished samples read as moved (moved only); reference = camera A's t_turn frame + masks (as e3_curve.read)."""
    sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    if os.path.exists(a.dest):
        raise SystemExit('refusing to overwrite %s' % a.dest)
    rr = json.load(open(OO + '/T3/readout_real.json'))
    base = Path(a.out) / ('p%d' % a.point)
    keep = {int(x) for x in a.samples.split(',')} if a.samples else None
    p, per = {}, {}
    for s, fr in sorted(rr['frames'].items()):
        pins = sorted(int(k) for k in rr['pins'][s]) if s in rr['pins'] else []
        fins = sorted(base.glob(s.replace('/', '__') + '/sample*_seed*/FINISHED'))
        if keep is not None:
            fins = [x for x in fins if int(x.parent.name.split('_')[0][6:]) in keep]
        if not fins or not pins:
            continue
        seq = g.Seq(s)
        A = sm.Cam(seq, fr['camera'], fr['t_turn'])
        reads = []
        for fin in fins:
            F = np.array(Image.open(fin.parent / 'readout_frame.png'))[..., :3]
            out, _ = read(F, A, pins)
            reads.append({k: not v['stayed'] for k, v in out.items()})
        for k in pins:
            v = [r[k] for r in reads if k in r]
            if v:
                p['%s|%d' % (s, k)] = float(np.mean(v)); per['%s|%d' % (s, k)] = len(v)
    json.dump(dict(point=a.point, samples=a.samples or 'all', K_per_pin=per, p=p, clips=str(base)), open(a.dest, 'w'))
    print('sys p', a.point, 'pins', len(p), 'K min/max', min(per.values()) if per else None, max(per.values()) if per else None)


def cmd_check(a):
    """(1) control with a state picture vs the grey one (E.build): identical mask, differences only in model frames ret-3..ret
    and only inside the camera columns, the picture there unchanged; (2) state_root null -> control identical to the one
    e3_curve.generate_clip builds (E.build(real, N, H, W)) for a real unit, full size and dry size."""
    rng = np.random.default_rng(0)
    d = E.RAW / 'bowling' / 'scene_00032'
    cam = sorted(x.name for x in d.iterdir() if (x / 'rgb').is_dir())[0]
    real = [np.array(Image.open(d / cam / 'rgb' / ('%05d.jpg' % i)))[..., :3] for i in range(10, 31)]
    arr = lambda fr: np.stack([np.array(x) for x in fr]).astype(int)
    ok = True
    for (H, W, N, nk, gap) in [(480, 832, 45, 21, 22), (480, 832, 29, 5, 9), (480, 832, 81, 21, 40), (96, 160, 17, 5, 6),
                               (480, 832, 25, 21, 1), (480, 832, 25, 21, 2), (96, 160, 17, 11, 2)]:
        ctx = real[-nk:]
        ret = min(ST.ret_model(nk, gap), N - 1)
        pic = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        gv, gm, gx = E.build(ctx, N, H, W)
        sv, sm_, sx, hold = ST.build_endstate(ctx, pic, N, H, W, ret)
        gv, sv, gm, sm_ = arr(gv), arr(sv), arr(gm), arr(sm_)
        diff = np.abs(gv - sv).sum(-1) > 0
        changed = [i for i in range(N) if diff[i].any()]
        cw = 640 if W >= 640 else W
        out_cam = np.ones(W, bool); out_cam[sx:sx + cw] = False
        c = dict(mask_identical=bool((gm == sm_).all()), x0_same=gx == sx, hold_is_ret_minus3_to_ret=hold == list(range(max(nk, ret - 3), ret + 1)) and len(hold) > 0,
                 look_untouched=not diff[:nk].any(),
                 changed_frames_are_hold=changed == hold, no_change_outside_camera_columns=not diff[:, :, out_cam].any(),
                 mask_one_after_look=bool((sm_[nk:] == 255).all()))
        if W >= 640:
            c['picture_pixels_exact'] = bool(all((sv[i, :, sx:sx + 640] == pic).all() for i in hold))
            c['side_bands_grey_after_look'] = bool((sv[nk:, :, out_cam] == 128).all())
        print('picture: H=%d W=%d N=%d look=%d ret=%d hold=%s changed=%s' % (H, W, N, nk, ret, hold, changed), c)
        ok = ok and all(c.values())
    for s in ('bowling/train/scene_00001', 'bowling/train/scene_00007'):           # real units, state_root null
        spec = dict(C.clip_spec(0, s), seed=0, sample=0, state_root=None)
        for dry in (False, True):
            cam, idx, vid, msk, x0, N, H, W, steps, ri, hold = control(spec, dry)
            _, _, real_ = C.real_frames(spec)
            if dry:
                real_ = real_[-5:]
            ev, em, ex = E.build(real_, N, H, W)                  # what e3_curve.generate_clip passes to the pipe
            same = ex == x0 and len(vid) == len(ev) and all((np.array(x) == np.array(y)).all() for x, y in zip(vid, ev)) \
                and all((np.array(x) == np.array(y)).all() for x, y in zip(msk, em)) and hold == []
            print('null state_root == e3_curve control: %s dry=%s N=%d -> %s' % (s, dry, N, same)); ok = ok and same
    print('CHECK', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def cmd_smokecheck(a):
    """checks used by jobs/sys_smoke.sh (also run on the --dry outputs): training finished with the asked steps, adapter saved;
    a.clips clips FINISHED with the right frame count and the unit's state frames; a.failed units FAILED with MissingState and
    no clip. Exit 1 on any failure."""
    import glob
    S = a.dir; ok = True
    def chk(c, msg):
        nonlocal ok
        print(('PASS ' if c else 'FAIL ') + msg); ok = ok and bool(c)
    fin = S + '/adapter/FINISHED'
    tj = json.load(open(fin)) if os.path.exists(fin) else {}
    chk(tj.get('steps') == a.steps, 'training steps %s of %d' % (tj.get('steps'), a.steps))
    chk(os.path.isdir(S + '/adapter/final'), 'adapter saved')
    print('training: skipped windows %s (unique %s), seconds %s' % (tj.get('skipped_windows'), tj.get('skipped_unique_windows_sum_over_ranks'), tj.get('seconds')))
    st = [json.loads(l) for l in open(S + '/adapter/train_rank0.jsonl') if '"event": "step"' in l] if tj else []
    if len(st) >= 6:
        print('seconds per step (last 5):', round((st[-1]['sec'] - st[-6]['sec']) / 5, 2))
    fins = glob.glob(S + '/clips_*/p*/*/sample*_seed*/FINISHED'); fails = glob.glob(S + '/clips_*/p*/*/sample*_seed*/FAILED')
    chk(len(fins) == a.clips, 'clips finished %d of %d' % (len(fins), a.clips))
    import imageio
    for f in fins:
        d = os.path.dirname(f); m = json.load(open(d + '/meta.json'))
        nfr = sum(1 for _ in imageio.get_reader(d + '/clip.mp4'))
        rf = Image.open(d + '/readout_frame.png').size
        same = (m['state_picture_frame'] == m['t_return'] and len(m['hold_model_frames']) == 4
                and m['hold_model_frames'][-1] == m['readout_model_frame']) if m['state_root'] else m['hold_model_frames'] == []
        chk(nfr == m['n_frames'] and rf == (640, 480) and same,
            '%s: %d frames (n_frames %d), readout %s, picture rule ok %s (held on %s), lora %s, %.0f s' % (
                d.split('/clips_')[-1], nfr, m['n_frames'], rf, same, m['hold_model_frames'], bool(m.get('lora')), m['clip_seconds']))
    chk(len(fails) == a.failed, 'units FAILED %d (expected %d: missing state frames)' % (len(fails), a.failed))
    for f in fails:
        d = os.path.dirname(f)
        chk('MissingState' in open(f).read() and not os.path.exists(d + '/clip.mp4'), '%s failed on MissingState, no clip written' % d.split('/clips_')[-1])
    print('SMOKECHECK', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    sc = sp.add_parser('smokecheck'); sc.add_argument('--dir', required=True); sc.add_argument('--steps', type=int, default=10)
    sc.add_argument('--clips', type=int, default=2); sc.add_argument('--failed', type=int, default=1)
    u = sp.add_parser('units'); u.add_argument('--points', default='0,2,8'); u.add_argument('--samples', default='0,1,2,3')
    u.add_argument('--state-root', required=True, help='path; may contain {sample}'); u.add_argument('--row', required=True)
    u.add_argument('--queue', required=True); u.add_argument('--fold', type=int, default=-1); u.add_argument('--scenes-file', default='')
    u.add_argument('--lora', default=''); u.add_argument('--seed', type=int, default=-1, help='-1: seed = sample index')
    u.add_argument('--order', type=int, default=0); u.add_argument('--allow-test-states', action='store_true')
    u.add_argument('--needs', default='', help='write {scene|camera: [real frame indices]} the renderer must provide')
    w = sp.add_parser('worker'); w.add_argument('--root', required=True); w.add_argument('--out', required=True); w.add_argument('--tag', required=True)
    w.add_argument('--dry', action='store_true'); w.add_argument('--deadline', type=float, default=0)
    w.add_argument('--hard-end', type=float, default=0); w.add_argument('--queues', default='main')
    r = sp.add_parser('requeue'); r.add_argument('--root', required=True)
    rd = sp.add_parser('read'); rd.add_argument('--point', type=int, required=True); rd.add_argument('--out', required=True)
    rd.add_argument('--dest', required=True); rd.add_argument('--samples', default='')
    sp.add_parser('check')
    a = ap.parse_args()
    dict(units=cmd_units, worker=cmd_worker, requeue=C.cmd_requeue, read=cmd_read, check=cmd_check, smokecheck=cmd_smokecheck)[a.cmd](a)


if __name__ == '__main__':
    main()
