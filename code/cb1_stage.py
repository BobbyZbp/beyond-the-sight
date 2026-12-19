"""CB1 item 4: STAGE (never run) the cube video units, in a NEW run folder jobs/run_cube_cb1/ (jobs/run_cube exists: the Dec-10
cube clips of seeds 0-3 at +0 / +8, its queue holds 824 done units; a worker or a --dry pointed there would write into the real
tree, so nothing here touches it).

Rows (dev cube recordings only; kept = cube/tturn_dev.json excluded None; point k usable iff t_turn index + k < t_return index):
 (a) BASE_CUBE: VACE-1.3B, e3_curve.py worker (the bowling BASE code path, as the Dec-10 cube clips), cube prompt (PROTOCOL A2),
     seed 0. +0 and +8 seed 0 ALREADY EXIST (jobs/run_cube/clips/p{0,8}/<scene>/seed0, made by the same code path and spec);
     only +2 is staged here (108 units). The spec writer is checked against the 412 existing seed-0/1 unit files of run_cube.
 (b) FROZEN_VIDEO_CUBE: no GPU: the last look frame held (camera A real frame at look_end) = code/cb1_frozen_cube.py; its unit
     list is written here (314 units: +0 108, +2 108, +8 98).
 (c) LORA_GT_CUBE (transfer row): the bowling-trained render-LoRA jobs/run_sys/f0/adapter/step00750 fed cube GROUND-TRUTH state
     pictures (sys/states_cube/GT, code/cb1_states.py), sys_infer.py worker (unchanged) through the launcher code/cb1_worker.py
     (DevSeq + tripwire; per-unit prompt), points +0 / +2 / +8, sample 0, seed 0 (314 units). Prompt: the cube prompt (A2) by
     default (the commander decides; the adapter was trained with the bowling prompt; --lora-prompt bowling stages the other).
Queue layout as the bowling workers: <RUN>/queue/main/{todo,claimed,done}, <RUN>/clips*, <RUN>/logs.

    PYTHONPATH= python code/cb1_stage.py check      -> compares the spec writer with run_cube's done units (no file written)
    PYTHONPATH= python code/cb1_stage.py stage      -> writes the unit files (refuses to overwrite)
    PYTHONPATH= python code/cb1_stage.py cost       -> clip counts and node-hours from the measured per-frame times
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402

RUN = Path(L.OO + '/jobs/run_cube_cb1')
OLD = Path(L.OO + '/jobs/run_cube')
KEEP, FPS_MODEL, FPS_REAL = 21, 16.0, 15.0            # e3_vace_continue.KEEP / FPS_MODEL, e3_curve.FPS_REAL
CUBE_PROMPT = 'A static camera view of a wooden table with stacks of colourful toy cubes and a hand pushing one of them.'
BOWL_PROMPT = 'A static camera view of a wooden table with colourful bowling pins and a white ball rolling toward them.'
ADAPTER = L.OO + '/jobs/run_sys/f0/adapter/step00750'
STATES = L.OO + '/sys/states_cube/GT'
POINTS = (0, 2, 8)


def spec(scene, point, row):
    L.tripwire()
    r = L.kept()[scene]
    meta = json.load(open('%s/%s.json' % (L.CONV, scene)))
    fr = [int(f) for f in meta['frames']]
    t = int(r['t_turn_index'])
    if t + point >= len(fr) - 1:
        return None
    look_end, t_ret = fr[t + point], fr[-1]
    gap = t_ret - look_end
    n = KEEP + int(math.ceil(gap * FPS_MODEL / FPS_REAL)); n += (-(n - 1)) % 4
    return dict(point=point, scene=scene, t_turn=fr[t], look_end=look_end, t_return=t_ret, gap=gap, n_frames=n)


def cmd_check():
    """the Dec-10 cube units (run_cube/queue/main/done/3{0,1}_p{0,8}_<scene>_s<seed>.json) must equal spec() exactly."""
    n = bad = 0
    for p in (0, 8):
        for s in sorted(L.kept()):
            u = spec(s, p, 'CUBE')
            if u is None:
                continue
            for seed, pre in ((0, '30'), (1, '30')):
                f = OLD / 'queue/main/done' / ('%s_p%d_%s_s%d.json' % (pre, p, s.split('/')[-1], seed))
                old = json.loads(f.read_text())
                new = dict(u, seed=seed, prompt=CUBE_PROMPT, row='CUBE')
                n += 1; bad += int(old != new)
                if old != new:
                    print('DIFF', f.name, old, new)
    print('spec check vs run_cube done units (seeds 0-1, +0/+8):', n, 'compared,', bad, 'differ ->', 'PASS' if bad == 0 and n else 'FAIL')
    ex = {p: sum((OLD / 'clips' / ('p%d' % p) / s.replace('/', '__') / 'seed0' / 'FINISHED').exists() for s in L.kept()) for p in (0, 8)}
    print('existing seed-0 clips with FINISHED in run_cube: +0 %d, +8 %d' % (ex[0], ex[8]))
    return bad == 0


def write(q, name, u):
    q.mkdir(parents=True, exist_ok=True)
    f = q / name
    if f.exists():
        raise SystemExit('refusing to overwrite %s' % f)
    f.write_text(json.dumps(u))


def cmd_stage(lora_prompt='cube'):
    assert cmd_check()
    kept = sorted(L.kept())
    cams = {s: L.readout_frames()[s]['camera'] for s in kept}
    na = nb = nc = 0
    # (a) BASE_CUBE +2 seed 0
    for s in kept:
        u = spec(s, 2, 'CUBE')
        if u:
            write(RUN / 'base/queue/main/todo', '32_p2_%s_s0.json' % s.split('/')[-1], dict(u, seed=0, prompt=CUBE_PROMPT, row='CUBE')); na += 1
    for d in ('claimed', 'done'):
        (RUN / 'base/queue/main' / d).mkdir(parents=True, exist_ok=True)
    (RUN / 'base/logs').mkdir(parents=True, exist_ok=True)
    # (b) FROZEN_VIDEO_CUBE unit list
    fz = []
    for p in POINTS:
        for s in kept:
            u = spec(s, p, 'FROZEN')
            if u:
                fz.append(dict(u, row='FROZEN_VIDEO_CUBE', camera=cams[s])); nb += 1
    (RUN / 'frozen_video').mkdir(parents=True, exist_ok=True)
    f = RUN / 'frozen_video/units.json'
    if f.exists():
        raise SystemExit('refusing to overwrite %s' % f)
    json.dump(fz, open(f, 'w'), indent=0)
    # (c) LORA_GT_CUBE
    pr = CUBE_PROMPT if lora_prompt == 'cube' else BOWL_PROMPT
    for p in POINTS:
        for s in kept:
            u = spec(s, p, 'LORA')
            if u:
                write(RUN / 'lora_gt/queue/main/todo', '40_LORA_GT_CUBE_p%d_k0_%s.json' % (p, s.split('/')[-1]),
                      dict(u, sample=0, seed=0, state_root=STATES, row='LORA_GT_CUBE', camera=cams[s], lora=ADAPTER, prompt=pr)); nc += 1
    for d in ('claimed', 'done'):
        (RUN / 'lora_gt/queue/main' / d).mkdir(parents=True, exist_ok=True)
    (RUN / 'lora_gt/logs').mkdir(parents=True, exist_ok=True)
    print('staged: (a) BASE_CUBE +2 s0 %d | (b) FROZEN_VIDEO_CUBE %d (unit list) | (c) LORA_GT_CUBE %d (prompt %s)' % (na, nb, nc, lora_prompt))


def cmd_cost(spf_base=1.75, spf_lora=1.64, load_s=45, gpus=4, margin=1.25):
    """per-GPU seconds per model frame measured from the worker logs (jobs/run_cube/logs: 824 cube clips, median 1.75 s/frame,
    64.8 s/clip; jobs/run_sys/f0/logs: 92 adapter clips, median 1.64 s/frame, 60.6 s/clip, mean 80.2)."""
    kept = sorted(L.kept())
    out = {}
    for name, pts, spf in (('BASE_CUBE +2 (new)', (2,), spf_base), ('BASE_CUBE +0/+8 seed 0 (exist)', (0, 8), spf_base),
                           ('LORA_GT_CUBE +0/+2/+8', POINTS, spf_lora)):
        fr = [spec(s, p, '')['n_frames'] for p in pts for s in kept if spec(s, p, '')]
        gpu_s = sum(fr) * spf
        out[name] = dict(clips=len(fr), model_frames=sum(fr), gpu_hours=round(gpu_s / 3600, 2),
                         node_hours=round((gpu_s / gpus + load_s) / 3600, 2), node_hours_with_margin=round(margin * (gpu_s / gpus + load_s) / 3600, 2))
    print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'check':
        cmd_check()
    elif c == 'stage':
        cmd_stage('bowling' if '--lora-prompt' in sys.argv and sys.argv[sys.argv.index('--lora-prompt') + 1] == 'bowling' else 'cube')
    elif c == 'cost':
        cmd_cost()
