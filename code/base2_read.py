"""Card D: read out the base2 rows (decision.md C5) exactly as e3_curve.py `read` (which made T3/video_s012_p{k}.json): per pin,
p = share of the recording's finished clips read as moved (readout_rule.read against camera A's t_turn frame + masks; pins =
T3/readout_real.json "pins"). CPU only.
    python base2_read.py --row P1|P2|P3|FREEZE|REVERSE|NOBALL|FROZEN|BASE --point K [--clips DIR] [--seeds 0] [--scenes a,b] [--dest F]
Default clips: jobs/run_base2/clips_B2_<row> (seed dirs); FROZEN: sys/frozen_video (no seed level: one sample per recording);
BASE: jobs/run_video/clips (the existing base row; used to test this reader against T3/video_s012_p{k}.json).
Default dest: T3/base2_<row>_p{k}.json, format of T3/video_s012_p{k}.json: {"point", "seeds", "K_per_pin": {"scene|object": n},
"p": {"scene|object": share read as moved}, "clips"}. Refuses to overwrite an existing dest unless --force.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
ROWS = ('P1', 'P2', 'P3', 'FREEZE', 'REVERSE', 'NOBALL', 'FROZEN', 'BASE')


def default_clips(row):
    if row == 'FROZEN':
        return OO + '/sys/frozen_video'
    if row == 'BASE':
        return OO + '/jobs/run_video/clips'
    return OO + '/jobs/run_base2/clips_B2_%s' % row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True, choices=ROWS); ap.add_argument('--point', type=int, required=True, choices=(0, 2, 8))
    ap.add_argument('--clips', default=''); ap.add_argument('--seeds', default='', help='comma list (default: 0 for B2 rows, all for BASE)')
    ap.add_argument('--scenes', default='', help='comma list of recordings (default: every dev recording)')
    ap.add_argument('--dest', default=''); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    dest = a.dest or (OO + '/T3/base2_%s_p%d.json' % (a.row, a.point))
    if os.path.exists(dest) and not a.force:
        sys.exit('refusing to overwrite %s (use --force)' % dest)
    sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
    sys.path.insert(1, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src')
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    clips = a.clips or default_clips(a.row)
    base = Path(clips) / ('p%d' % a.point)
    seeds = a.seeds or ('' if a.row == 'BASE' else '0')
    scenes = a.scenes.split(',') if a.scenes else sorted(rr['frames'])
    p, per, n_rec = {}, {}, 0
    for s in scenes:
        fr = rr['frames'][s]
        pins = sorted(int(k) for k in rr['pins'][s]) if s in rr['pins'] else []
        d = base / s.replace('/', '__')
        if a.row == 'FROZEN':
            fins = [d / 'FINISHED'] if (d / 'FINISHED').exists() else []
        else:
            fins = sorted(d.glob('seed*/FINISHED'))
            if seeds:
                keep = {'seed%s' % x for x in seeds.split(',')}
                fins = [x for x in fins if x.parent.name in keep]
        if not fins or not pins:
            continue
        n_rec += 1
        A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
        reads = []
        for fin in fins:
            F = np.array(Image.open(fin.parent / 'readout_frame.png'))[..., :3]
            out, _ = read(F, A, pins)
            reads.append({k: not v['stayed'] for k, v in out.items()})
        for k in pins:
            v = [r[k] for r in reads if k in r]
            if v:
                p['%s|%d' % (s, k)] = float(np.mean(v)); per['%s|%d' % (s, k)] = len(v)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(point=a.point, row=a.row, seeds=seeds or 'all', K_per_pin=per, p=p, clips=str(base), recordings=n_rec), open(dest, 'w'))
    print('base2 read', a.row, 'p', a.point, 'recordings', n_rec, 'pins', len(p), 'K min/max',
          min(per.values()) if per else None, max(per.values()) if per else None, '->', dest)


if __name__ == '__main__':
    main()
