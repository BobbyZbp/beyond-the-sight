"""Card S3 (role scorer): read the base2 rows (P1-P3, probes FREEZE / REVERSE / NOBALL) and the Tier 0 renders with read-outs
v1 / v2 / v3, exactly as the existing readers do; only the sample paths differ. CPU only, one process. New files only.
Reader logic copied from code/base2_read.py (v1, B2 rows), code/reread2.py (v2: same loop, read function readout2.read) and
code/reread3.py `reread` (v3: readout3.read3 on each sample, plus the v3 class of the REAL return frame Cam(camera, t_return)).
scenes = sorted(T3/readout_real.json "frames"); pins = sorted readout_real.json "pins"[scene]; A = Cam(Seq(s), camera, t_turn).
Samples:
  B2 rows  : jobs/run_base2/clips_B2_<ROW>/p{k}/<scene>/seed{s}/readout_frame.png where seed{s}/FINISHED exists (default seed 0)
  BASE     : jobs/run_video/clips/p{k}/<scene>/seed{s}/readout_frame.png (only for golden checks / the probe reference BASE_S0)
  T0:<dir> : sys/t0/<dir>/p{k}/s{i}/<scene>/<camera>/<t_return:05d>.png, i < NS[dir] (as code/t0_read.py), existing files only
Outputs (refuse to overwrite):
  v1 -> --out (format of base2_read.py)      v2 -> --out (base2_read.py format + "per_sample", "readout": "v2")
  v3 -> --out (format of reread3.py: row, point, readout, thresholds, seeds, numbers_fields, per_sample, numbers, K_per_pin,
        real, real_numbers, shift, real_shift, clips, recordings)
    python s3_read.py --row P1|...|BASE|T0:GT --point K --readout v1|v2|v3 --out FILE [--name NAME] [--seeds 0] [--scenes a,b]
"""
import argparse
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
NUM = ('s0', 's_best', 'disp', 'new', 'tab')
NS = {'GT': 1, 'SYS': 4, 'SYS-C': 4, 'NOGATE': 4, 'NAIVE': 4, 'SYS_A0': 4, 'SYSC_A0': 4}   # as code/t0_read.py
# Tier 0 folder -> row name in the S3 tables (ROWS.md: SYS_A0 = "ours", SYS = SYSFIX, SYS-C = SYSFIX-C, NOGATE = NOGATEFIX)
T0NAMES = [('GT', 'T0_GT'), ('SYS_A0', 'T0_SYS'), ('SYSC_A0', 'T0_SYSC_A0'), ('NAIVE', 'T0_NAIVE'), ('SYS', 'T0_SYSFIX'),
           ('SYS-C', 'T0_SYSFIX-C'), ('NOGATE', 'T0_NOGATEFIX')]
_REAL = {}


def samples(row, point, scene, fr, seeds):
    """-> list of (seed label, png path) for the samples that exist, in seed / sample order."""
    s = scene.replace('/', '__')
    if row.startswith('T0:'):
        d = row[3:]
        ps = [(str(i), Path(OO) / 'sys/t0' / d / ('p%d' % point) / ('s%d' % i) / s / str(fr['camera']) / ('%05d.png' % int(fr['t_return'])))
              for i in range(NS[d])]
        return [x for x in ps if x[1].exists()]
    base = Path(OO + '/jobs/run_video/clips') if row == 'BASE' else Path(OO + '/jobs/run_base2/clips_B2_%s' % row)
    d = base / ('p%d' % point) / s
    fins = sorted(d.glob('seed*/FINISHED'))
    keep = {'seed%s' % x for x in seeds}
    return [(x.parent.name[4:], x.parent / 'readout_frame.png') for x in fins if x.parent.name in keep]


def run(row, point, version, seeds, scenes_only, name):
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    if version == 'v1':
        from readout_rule import read
    elif version == 'v2':
        from readout2 import read
    else:
        import readout3 as R3
    rr = json.load(open(OO + '/T3/readout_real.json'))
    p, per, ps, n_rec, nclips = {}, {}, {}, 0, 0
    num, real, realn, shift, rshift = {}, {}, {}, {}, {}
    for sc in sorted(rr['frames']):
        if scenes_only and sc not in scenes_only:
            continue
        fr = rr['frames'][sc]
        pins = sorted(int(k) for k in rr['pins'][sc]) if sc in rr['pins'] else []
        sd = samples(row, point, sc, fr, seeds)
        if not sd or not pins:
            continue
        n_rec += 1; nclips += len(sd)
        seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn'])
        reads, shs = [], []
        for _, f in sd:
            F = np.array(Image.open(f))[..., :3]
            if version == 'v3':
                o, reg = R3.read3(F, A, pins); reads.append(o); shs.append(reg['shift'])
            else:
                out, _ = read(F, A, pins)
                reads.append({k: not v['stayed'] for k, v in out.items()})
        if version == 'v3':
            if (sc, tuple(pins)) not in _REAL:   # same frame, same code: computed once per process (T0 batch)
                Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
                _REAL[(sc, tuple(pins))] = R3.read3(Rf.rgb, A, pins)
            o_real, reg_real = _REAL[(sc, tuple(pins))]; rshift[sc] = reg_real['shift']; shift[sc] = shs
        for k in pins:
            v = [r[k] for r in reads if k in r]
            if not v:
                continue
            key = '%s|%d' % (sc, k)
            if version == 'v3':
                ps[key] = [x['cls'] for x in v]; num[key] = [[x[n] for n in NUM] for x in v]; per[key] = len(v)
                if k in o_real:
                    real[key] = o_real[k]['cls']; realn[key] = [o_real[k][n] for n in NUM]
            else:
                p[key] = float(np.mean(v)); per[key] = len(v); ps[key] = [int(x) for x in v]
    src = row if row.startswith('T0:') else ('jobs/run_video/clips' if row == 'BASE' else 'jobs/run_base2/clips_B2_%s' % row) + '/p%d' % point
    if version == 'v3':
        return dict(row=name or row, point=point, readout='v3', thresholds=R3.THRESH, seeds=list(seeds), numbers_fields=list(NUM),
                    per_sample=ps, numbers=num, K_per_pin=per, real=real, real_numbers=realn, shift=shift, real_shift=rshift,
                    clips=nclips, recordings=n_rec, source=src)
    out = dict(point=point, row=name or row, seeds=','.join(seeds), K_per_pin=per, p=p, clips=src, recordings=n_rec)
    if version == 'v2':
        out['per_sample'] = ps; out['readout'] = 'v2'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True); ap.add_argument('--point', type=int, required=True, choices=(0, 2, 8))
    ap.add_argument('--readout', required=True, choices=('v1', 'v2', 'v3')); ap.add_argument('--out', required=True)
    ap.add_argument('--name', default=''); ap.add_argument('--seeds', default='0'); ap.add_argument('--scenes', default='')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    dest = Path(a.out)
    seeds = a.seeds.split(',') if not a.row.startswith('T0:') else []
    scenes = set(a.scenes.split(',')) if a.scenes else None
    if a.row.startswith('T0:') and a.readout == 'v3':
        # batched T0 pass: every T0 row of this point not yet written (names T0NAMES, files <dir of --out>/<name>_p<k>.json),
        # sharing the real-frame read; a later call for a row already written by the batch exits 0.
        if dest.exists():
            print('s3_read v3', a.row, 'p%d' % a.point, 'already written by the batched T0 pass ->', dest); return
        for d, n in T0NAMES:
            f = dest.parent / ('%s_p%d.json' % (n, a.point))
            if f.exists():
                continue
            out = run('T0:' + d, a.point, 'v3', [], scenes, n)
            with open(f, 'x') as fh:
                json.dump(out, fh)
            cnt = {c: sum(v.count(c) for v in out['per_sample'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
            rc = {c: sum(v == c for v in out['real'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
            print('s3_read v3 T0:%s p%d recordings %d clips %d objects %d K %s sample classes %s real %s -> %s' % (
                d, a.point, out['recordings'], out['clips'], len(out['per_sample']), sorted(set(out['K_per_pin'].values())), cnt, rc, f), flush=True)
        return
    if dest.exists():
        sys.exit('refusing to overwrite %s' % dest)
    out = run(a.row, a.point, a.readout, seeds, scenes, a.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, 'x') as f:
        json.dump(out, f)
    if a.readout == 'v3':
        cnt = {c: sum(v.count(c) for v in out['per_sample'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
        rc = {c: sum(v == c for v in out['real'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
        print('s3_read v3', a.row, 'p%d' % a.point, 'recordings', out['recordings'], 'clips', out['clips'], 'objects',
              len(out['per_sample']), 'K', sorted(set(out['K_per_pin'].values())), 'sample classes', cnt, 'real', rc, '->', dest)
    else:
        print('s3_read', a.readout, a.row, 'p%d' % a.point, 'recordings', out['recordings'], 'pins', len(out['p']), 'K',
              sorted(set(out['K_per_pin'].values())), 'samples moved', sum(sum(v) for v in out.get('per_sample', {}).values()), '->', dest)


if __name__ == '__main__':
    main()
