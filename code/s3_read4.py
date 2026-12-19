"""Card S3 addendum (role scorer): read video rows with read-out v4 (code/readout4.py, frozen, sha256 checked here), several rows
in ONE pass per point (the real return frame and the reference camera are built once per recording and shared; same code, same
frame, so the "real" class is identical to code/reread4.py's). Per-row logic copied from code/reread4.py `reread`:
scenes = sorted(T3/readout_real.json "frames"); pins = sorted readout_real.json "pins"[scene]; A = Cam(Seq(s), camera, t_turn);
per sample read4(readout frame, A, pins); real = read4(Cam(camera, t_return).rgb, A, pins). Output per row: T3r4/<NAME>_p<k>.json in
reread4.py's format (+ "source"). New files only.
Row specs (NAME=SPEC, comma separated):
  BASE:0,1,2            jobs/run_video/clips/p{k}/<scene>/seed{s}
  LORA_D:0,1,2          jobs/run_lora/fF/clips_LORA_fF/p{k}/<scene>/seed{s} (the fold that holds the recording)
  FROZEN                sys/frozen_video/p{k}/<scene> (one sample)
  B2:<ROW>:<seeds>      jobs/run_base2/clips_B2_<ROW>/p{k}/<scene>/seed{s}    (P1-P3, FREEZE, REVERSE, NOBALL)
  B2S1:<ROW>:<seeds>    jobs/run_base2_s1/clips_B2_<ROW>/p{k}/<scene>/seed{s}
  B14:<seeds>           jobs/run_b14/clips14b/p{k}/<scene>/seed{s}          (VACE-14B +0)
  B3:<ROW>:<seeds>      jobs/run_base3/<ROW>/clips/p{k}/<scene>/seed{s}      (VACE14B, WANI2V14B, COGVX5BI2V)
  T0:<folder>           sys/t0/<folder>/p{k}/s{i}/<scene>/<camera>/<t_return:05d>.png, i < NS (as code/t0_read.py)
A sample counts if its FINISHED marker (video rows) or picture (T0) exists. With --need-all-seeds a recording enters a row only
if every listed seed is finished (so K is the same for every object).
    python s3_read4.py --point K --rows NAME=SPEC,... [--need-all-seeds] [--scenes a,b] [--outdir T3r4]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
E3R = B + '/deps/code/released-from-rest/results/render_test/e3_readout'
SRC = B + '/deps/code/released-from-rest/src'
sys.path.insert(0, OO + '/code'); sys.path.insert(1, E3R); sys.path.insert(2, SRC)
SHA = '5e8782b545cff02aeea0dee3c914eb3073b7eff3e8a53b5b8dfe44e66abbc6ac'
NUM = ('s0', 's_best', 'disp', 'new', 'tab', 'dn', 'dxw_top', 's0_top', 'occ0')   # as reread4.py
NS = {'GT': 1, 'SYS': 4, 'SYS-C': 4, 'NOGATE': 4, 'NAIVE': 4, 'SYS_A0': 4, 'SYSC_A0': 4}


def samples(spec, point, scene, fr, need_all):
    s = scene.replace('/', '__'); p = 'p%d' % point; parts = spec.split(':')
    if parts[0] == 'T0':
        d = parts[1]
        ps = [(str(i), Path(OO) / 'sys/t0' / d / p / ('s%d' % i) / s / str(fr['camera']) / ('%05d.png' % int(fr['t_return'])))
              for i in range(NS[d])]
        got = [x for x in ps if x[1].exists()]
        return got if (not need_all or len(got) == len(ps)) else []
    if parts[0] == 'FROZEN':
        d = Path(OO + '/sys/frozen_video') / p / s
        return [('', d / 'readout_frame.png')] if (d / 'FINISHED').exists() else []
    if parts[0] == 'BASE':
        dirs = [Path(OO + '/jobs/run_video/clips') / p / s]; seeds = parts[1]
    elif parts[0] == 'LORA_D':
        dirs = [Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d' % (f, f)) / p / s for f in range(5)]; seeds = parts[1]
    elif parts[0] == 'B2':
        dirs = [Path(OO + '/jobs/run_base2/clips_B2_%s' % parts[1]) / p / s]; seeds = parts[2]
    elif parts[0] == 'B2S1':
        dirs = [Path(OO + '/jobs/run_base2_s1/clips_B2_%s' % parts[1]) / p / s]; seeds = parts[2]
    elif parts[0] == 'B14':
        dirs = [Path(OO + '/jobs/run_b14/clips14b') / p / s]; seeds = parts[1]
    elif parts[0] == 'B3':
        dirs = [Path(OO + '/jobs/run_base3/%s/clips' % parts[1]) / p / s]; seeds = parts[2]
    else:
        raise ValueError(spec)
    seeds = seeds.split('/') if '/' in seeds else seeds.split('+') if '+' in seeds else list(seeds.replace(' ', ''))
    for d in dirs:   # LORA_D: the first fold with any finished seed (as reread4.py)
        got = [(x, d / ('seed%s' % x) / 'readout_frame.png') for x in seeds if (d / ('seed%s' % x) / 'FINISHED').exists()]
        if got:
            return got if (not need_all or len(got) == len(seeds)) else []
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, required=True, choices=(0, 2, 8)); ap.add_argument('--rows', required=True)
    ap.add_argument('--need-all-seeds', action='store_true'); ap.add_argument('--scenes', default='')
    ap.add_argument('--outdir', default=OO + '/T3r4')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    h = hashlib.sha256(open(OO + '/code/readout4.py', 'rb').read()).hexdigest()
    assert h == SHA, ('readout4.py hash changed', h)
    import readout4 as R4
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rows = [x.split('=', 1) for x in a.rows.split(',')]
    dests = {n: Path(a.outdir) / ('%s_p%d.json' % (n, a.point)) for n, _ in rows}
    for n, d in dests.items():
        if d.exists():
            sys.exit('refusing to overwrite %s' % d)
    rr = json.load(open(OO + '/T3/readout_real.json'))
    only = set(a.scenes.split(',')) if a.scenes else None
    R = {n: dict(per={}, num={}, K={}, real={}, realn={}, shift={}, rshift={}, clips=0, n_rec=0, seeds=set()) for n, _ in rows}
    for sc in sorted(rr['frames']):
        if only and sc not in only:
            continue
        fr = rr['frames'][sc]
        pins = sorted(int(k) for k in rr['pins'][sc]) if sc in rr['pins'] else []
        sds = {n: samples(sp, a.point, sc, fr, a.need_all_seeds) for n, sp in rows}
        if not pins or not any(sds.values()):
            continue
        seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn']); Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
        o_real, reg_real = R4.read4(Rf.rgb, A, pins)
        for n, sd in sds.items():
            if not sd:
                continue
            X = R[n]; X['n_rec'] += 1; X['clips'] += len(sd); X['rshift'][sc] = reg_real['shift']
            reads, shs = [], []
            for sl, f in sd:
                F = np.array(Image.open(f))[..., :3]
                o, reg = R4.read4(F, A, pins); reads.append(o); shs.append(reg['shift']); X['seeds'].add(sl)
            X['shift'][sc] = shs
            for k in pins:
                v = [r[k] for r in reads if k in r]
                if not v:
                    continue
                key = '%s|%d' % (sc, k)
                X['per'][key] = [x['cls'] for x in v]; X['num'][key] = [[x[q] for q in NUM] for x in v]; X['K'][key] = len(v)
                if k in o_real:
                    X['real'][key] = o_real[k]['cls']; X['realn'][key] = [o_real[k][q] for q in NUM]
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    for n, sp in rows:
        X = R[n]
        out = dict(row=n, point=a.point, readout='v4', thresholds=R4.THRESH, seeds=sorted(X['seeds']), numbers_fields=list(NUM),
                   per_sample=X['per'], numbers=X['num'], K_per_pin=X['K'], real=X['real'], real_numbers=X['realn'],
                   shift=X['shift'], real_shift=X['rshift'], clips=X['clips'], recordings=X['n_rec'], source=sp,
                   need_all_seeds=a.need_all_seeds)
        with open(dests[n], 'x') as f:
            json.dump(out, f)
        cnt = {c: sum(v.count(c) for v in X['per'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
        rc = {c: sum(v == c for v in X['real'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
        print('s3_read4', n, sp, 'p%d' % a.point, 'recordings', X['n_rec'], 'clips', X['clips'], 'objects', len(X['per']),
              'K', sorted(set(X['K'].values())), 'classes', cnt, 'real', rc, '->', dests[n], flush=True)


if __name__ == '__main__':
    main()
