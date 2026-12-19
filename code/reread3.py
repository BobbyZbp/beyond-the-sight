"""Card RO3: re-read a video row of tables/video_rows_manifest.json with read-out v3 (code/readout3.py). CPU only, one process.
New files only (refuses to overwrite). Same clips, same reference and same object set as code/reread2.py (whose v1/v2 paths
are imported unchanged and can be checked here with --golden2).

    python reread3.py --row BASE|LORA_D|FROZEN_VIDEO --point K [--seeds 0,1,2] [--outdir T3r3] [--out FILE] [--counts-only]
        -> <outdir>/<row>_p<K>.json  {"row", "point", "readout": "v3", "thresholds", "seeds",
             "per_sample": {"scene|object": [class per sample, seed order]},   class in STAYED / MOVED / GONE_ALTERED
             "numbers":    {"scene|object": [[s0, s_best, disp, new, tab] per sample]},
             "K_per_pin":  {"scene|object": number of samples read},
             "real":       {"scene|object": v3 class of the REAL return frame Cam(camera, t_return)}  (C26a i),
             "real_numbers", "shift": {"scene": [[dy, dx] per sample]}, "real_shift": {"scene": [dy, dx]}, "clips", "recordings"}
    python reread3.py --golden2 BASE|LORA_D|FROZEN_VIDEO --point K [--fold F]
        -> runs reread2's v2 path in memory and compares it with the stored T3r2 file (objects equal -> PASS); writes nothing.
Rows: BASE = jobs/run_video/clips/p{k}/<scene>/seed{s}; LORA_D = jobs/run_lora/fF/clips_LORA_fF/p{k}/<scene>/seed{s} (the fold
holding the recording, all five folds merged); FROZEN_VIDEO = sys/frozen_video/p{k}/<scene> (one sample, no seed level).
Reference A = Cam(camera, t_turn of T3/readout_real.json); objects = readout_real.json "pins"[scene] (read3 applies v2's skip
rules). Run with a clean environment (no RFR_* variables).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
E3R = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout'
SRC = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src'
sys.path.insert(0, OO + '/code'); sys.path.insert(1, E3R); sys.path.insert(2, SRC)
NUM = ('s0', 's_best', 'disp', 'new', 'tab')


def sample_dirs(row, point, scene, seeds):
    s = scene.replace('/', '__')
    if row == 'BASE':
        d = Path(OO + '/jobs/run_video/clips') / ('p%d' % point) / s
        return [(x, d / ('seed%s' % x)) for x in seeds if (d / ('seed%s' % x) / 'FINISHED').exists()]
    if row == 'LORA_D':
        for f in range(5):
            d = Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d' % (f, f)) / ('p%d' % point) / s
            got = [(x, d / ('seed%s' % x)) for x in seeds if (d / ('seed%s' % x) / 'FINISHED').exists()]
            if got:
                return got
        return []
    if row == 'FROZEN_VIDEO':
        d = Path(OO + '/sys/frozen_video') / ('p%d' % point) / s
        return [('', d)] if (d / 'FINISHED').exists() else []
    raise ValueError(row)


def reread(row, point, seeds, scenes_only=None):
    import readout3 as R3
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    per, num, K, real, realn, shift, rshift, clips, n_rec = {}, {}, {}, {}, {}, {}, {}, 0, 0
    for sc in sorted(rr['frames']):
        if scenes_only and sc not in scenes_only:
            continue
        fr = rr['frames'][sc]
        pins = sorted(int(k) for k in rr['pins'][sc]) if sc in rr['pins'] else []
        sd = sample_dirs(row, point, sc, seeds)
        if not sd or not pins:
            continue
        n_rec += 1; clips += len(sd)
        seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn']); Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
        o_real, reg_real = R3.read3(Rf.rgb, A, pins); rshift[sc] = reg_real['shift']
        reads, shs = [], []
        for _, d in sd:
            F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
            o, reg = R3.read3(F, A, pins); reads.append(o); shs.append(reg['shift'])
        shift[sc] = shs
        for k in pins:
            v = [r[k] for r in reads if k in r]
            if not v:
                continue
            key = '%s|%d' % (sc, k)
            per[key] = [x['cls'] for x in v]; num[key] = [[x[n] for n in NUM] for x in v]; K[key] = len(v)
            if k in o_real:
                real[key] = o_real[k]['cls']; realn[key] = [o_real[k][n] for n in NUM]
    return dict(row=row, point=point, readout='v3', thresholds=R3.THRESH, seeds=list(seeds), numbers_fields=list(NUM),
                per_sample=per, numbers=num, K_per_pin=K, real=real, real_numbers=realn, shift=shift, real_shift=rshift,
                clips=clips, recordings=n_rec)


def golden2(row, point):
    import reread2 as R2
    if row == 'LORA_D':
        res = []
        for f in range(5):
            new = R2.reread('LORA', point, f, 'v2'); old = json.load(open(OO + '/T3r2/' + R2.v1_name('LORA', point, f)))
            res.append(new == old)
            print('GOLDEN v2 LORA f%d p%d: objects equal %s' % (f, point, new == old))
        ok = all(res)
    else:
        r2 = {'BASE': 'BASE', 'FROZEN_VIDEO': 'FROZEN'}[row]
        new = R2.reread(r2, point, -1, 'v2'); old = json.load(open(OO + '/T3r2/' + R2.v1_name(r2, point, -1)))
        ok = new == old
        print('GOLDEN v2 %s p%d vs T3r2/%s: pins %d/%d, objects equal %s' % (row, point, R2.v1_name(r2, point, -1), len(new['p']), len(old['p']), ok))
    print('GOLDEN', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', choices=('BASE', 'LORA_D', 'FROZEN_VIDEO')); ap.add_argument('--point', type=int, choices=(0, 2, 8))
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--outdir', default=OO + '/T3r3'); ap.add_argument('--out', default='')
    ap.add_argument('--golden2', choices=('BASE', 'LORA_D', 'FROZEN_VIDEO'))
    ap.add_argument('--counts-only', action='store_true', help='print only counts (smoke test)')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    if a.golden2:
        sys.exit(golden2(a.golden2, a.point))
    seeds = a.seeds.split(',') if a.row != 'FROZEN_VIDEO' else ['']
    dest = Path(a.out) if a.out else Path(a.outdir) / ('%s_p%d.json' % (a.row, a.point))
    if dest.exists():
        sys.exit('refusing to overwrite %s' % dest)
    out = reread(a.row, a.point, seeds)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, 'x') as f:
        json.dump(out, f)
    cnt = {c: sum(v.count(c) for v in out['per_sample'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
    rc = {c: sum(v == c for v in out['real'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
    print('reread3', a.row, 'p%d' % a.point, 'seeds', a.seeds, 'recordings', out['recordings'], 'clips', out['clips'],
          'objects', len(out['per_sample']), 'sample classes', cnt, 'real-frame classes', rc, '->', dest)


if __name__ == '__main__':
    main()
