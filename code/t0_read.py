"""T0 Part 1 read-out: the E3 read-out on the T0 pictures (sys/t0/<ROW>/p{k}/s{s}/<scene>/<camera>/<t_return>.png), exactly as on
real return frames (code/ovf_score.py read_clips): A = scene_memory.Cam(seq, camera, t_turn of T3/readout_real.json), pins = the
objects listed in readout_real.json "pins"[scene], read(F, A, pins); moved = not stayed. No scoring here.
    python t0_read.py [--rows GT,SYS,SYS-C,NOGATE,NAIVE] [--points 0,2,8]
-> T3/t0_<ROW>_p{k}.json (read-out v1) and T3r2/t0_<ROW>_p{k}.json (read-out v2, code/readout2.py; decision C15) {"p": {"scene|object": share of samples read as moved}, "per_sample": {"scene|object": [0/1 per sample, in
   sample order s0..s3; null = picture missing or pin not read]}, "K_per_pin": {"scene|object": number of samples read}, ...}
   GT has K = 1. Files are rewritten as the batch fills in (atomic); "scenes_complete" counts recordings with every sample present.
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
T0 = OO + '/sys/t0'
sys.path.insert(0, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(0, B + '/deps/code/released-from-rest/src')
NS = {'GT': 1, 'SYS': 4, 'SYS-C': 4, 'NOGATE': 4, 'NAIVE': 4, 'SYS_A0': 4, 'SYSC_A0': 4}
# folder -> row name (decision C13; sys/t0/ROWS.md): SYS = SYSFIX, SYS-C = SYSFIX-C, NOGATE = NOGATEFIX; SYS_A0 = 'ours'
ROWNAME = {'SYS': 'SYSFIX', 'SYS-C': 'SYSFIX-C', 'NOGATE': 'NOGATEFIX'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default='GT,SYS,SYS-C,NOGATE,NAIVE,SYS_A0,SYSC_A0'); ap.add_argument('--points', default='0,2,8')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'read in a clean environment (no RFR_ variables), as on real frames'
    from readout_rule import read as read1
    sys.path.insert(0, OO + '/code')
    from readout2 import read as read2
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    READERS = {'v1': (read1, 'T3'), 'v2': (read2, 'T3r2')}
    rr = json.load(open(OO + '/T3/readout_real.json'))
    scenes = sorted(rr['frames'])
    rows = a.rows.split(','); points = [int(x) for x in a.points.split(',')]
    res = {(v, r, k): dict(p={}, per_sample={}, K_per_pin={}, scenes_complete=0, scenes_any=0) for v in READERS for r in rows for k in points}
    for sc in scenes:
        fr = rr['frames'][sc]; ids = sorted(int(k) for k in rr['pins'][sc]); cam, tr = fr['camera'], int(fr['t_return'])
        pics = {(r, k, s): Path(T0) / r / ('p%d' % k) / ('s%d' % s) / sc.replace('/', '__') / str(cam) / ('%05d.png' % tr)
                for r in rows for k in points for s in range(NS[r])}
        if not any(p.exists() for p in pics.values()):
            continue
        seq = g.Seq(sc); A = sm.Cam(seq, cam, fr['t_turn'])
        for r in rows:
            for k in points:
                ps = [pics[(r, k, s)] for s in range(NS[r])]
                if not any(p.exists() for p in ps):
                    continue
                imgs = [np.array(Image.open(p))[..., :3] if p.exists() else None for p in ps]
                for ver, (read, _) in READERS.items():
                  R = res[(ver, r, k)]; R['scenes_any'] += 1; R['scenes_complete'] += int(all(p.exists() for p in ps))
                  reads = []
                  for im in imgs:
                    if im is not None:
                        out, _ = read(im, A, ids)
                        reads.append({o: int(not v['stayed']) for o, v in out.items()})
                    else:
                        reads.append(None)
                  for o in ids:
                    v = [(x.get(o) if x is not None else None) for x in reads]
                    got = [x for x in v if x is not None]
                    key = '%s|%d' % (sc, o)
                    R['per_sample'][key] = v; R['K_per_pin'][key] = len(got)
                    if got:
                        R['p'][key] = float(np.mean(got))
    for (ver, r, k), R in res.items():
        R.update(row=r, row_name=ROWNAME.get(r, r), point=k, n_samples=NS[r], readout_version=ver,
                 readout=('e3_readout/readout_rule.read' if ver == 'v1' else 'code/readout2.read (R2-RET)') + ', A = Cam(camera, readout_real t_turn)',
                 pictures='sys/t0/%s/p%d/s*/<scene>/<camera>/<t_return>.png (code/t0_batch.py)' % (r, k))
        f = Path(OO) / READERS[ver][1] / ('t0_%s_p%d.json' % (r, k)); tmp = f.with_suffix('.json.tmp')
        json.dump(R, open(tmp, 'w'), indent=0); os.replace(tmp, f)
        print(ver, f.name, 'scenes', R['scenes_any'], 'complete', R['scenes_complete'], 'pins', len(R['p']))


if __name__ == '__main__':
    main()
