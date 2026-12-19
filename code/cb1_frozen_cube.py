"""CB1 item 4 (b): FROZEN_VIDEO on cube_stacks (no GPU; the cube copy of code/base2_frozen.py). For every unit of
jobs/run_cube_cb1/frozen_video/units.json (kept DEV recordings x usable points +0/+2/+8; code/cb1_stage.py) the "clip" is the last
look frame held still, so its read-out frame is camera A's REAL frame at look_end (the same frame e3_curve.real_frames puts last
in the context), 640x480. Writes <out>/p{k}/<scene __>/readout_frame.png, meta.json, FINISHED. Never overwrites a FINISHED unit.
Runs under cb1_lib (DevSeq, tripwire).

    PYTHONPATH= python code/cb1_frozen_cube.py [--out DIR] [--limit N]     (default out jobs/run_cube_cb1/frozen_video/clips)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cb1_lib as L  # noqa: E402

L.install()
import e3_curve as C  # noqa: E402  (real_frames, unchanged; uses gs_cache.Seq -> DevSeq)

RUN = L.OO + '/jobs/run_cube_cb1/frozen_video'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=RUN + '/clips'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    units = json.load(open(RUN + '/units.json'))
    if a.limit:
        units = units[:a.limit]
    n = 0
    for u in units:
        od = Path(a.out) / ('p%d' % u['point']) / u['scene'].replace('/', '__')
        if (od / 'FINISHED').exists():
            continue
        od.mkdir(parents=True, exist_ok=True)
        cam, idx, real = C.real_frames(u)
        assert idx[-1] == u['look_end'] and cam == u['camera'], (u, idx[-1], cam)
        f = np.asarray(real[-1])[..., :3]
        assert f.shape == (480, 640, 3), f.shape
        Image.fromarray(f).save(od / 'readout_frame.png')
        (od / 'meta.json').write_text(json.dumps(dict(u, readout_source='real frame look_end (last look frame held)', readout_real_frame=int(idx[-1]),
                                                      context_frames=idx, seed=None, written_by='code/cb1_frozen_cube.py (card CB1)'), indent=1))
        (od / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
        n += 1
    print('frozen cube frames written', n, 'in', a.out)


if __name__ == '__main__':
    main()
