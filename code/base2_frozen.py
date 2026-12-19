"""Card D row 3 (decision.md C5): FROZEN-memory video baseline, no GPU. For every dev recording (sorted T3/readout_real.json
"frames") and point +0, +2, +8, the "clip" is the last look frame held still, so its read-out frame IS the last look frame:
camera A's real frame at look_end (the same look_end, camera and raw frame e3_curve/sys_probe_curve use as the last context
frame; 640x480, the read-out frame size). Writes
    sys/frozen_video/p{k}/<scene with / as __>/readout_frame.png, meta.json, FINISHED
(no seed level: base2_read.py --row FROZEN reads this layout as one sample per recording). Never overwrites an existing frame.
    python base2_frozen.py [--out DIR] [--limit N]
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
import sys_probe_curve as E  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OO + '/sys/frozen_video'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames']
    dev = sorted(rr)[:a.limit] if a.limit else sorted(rr)
    n = 0
    for p in (0, 2, 8):
        for s in dev:
            od = Path(a.out) / ('p%d' % p) / s.replace('/', '__')
            if (od / 'FINISHED').exists():
                continue
            od.mkdir(parents=True, exist_ok=True)
            spec = E.clip_spec(p, s)
            cam, idx, real = E.real_frames(spec)
            assert idx[-1] == spec['look_end'] and cam == rr[s]['camera'], (s, p, idx[-1], spec['look_end'], cam)
            f = np.asarray(real[-1])[..., :3]
            assert f.shape == (480, 640, 3), f.shape
            Image.fromarray(f).save(od / 'readout_frame.png')
            (od / 'meta.json').write_text(json.dumps(dict(spec, row='B2_FROZEN', camera=cam, readout_source='real frame look_end (last look frame held)',
                                                          readout_real_frame=int(idx[-1]), seed=None, written_by='code/base2_frozen.py (card D)'), indent=1))
            (od / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S\n'))
            n += 1
    print('frozen frames written', n, 'in', a.out)


if __name__ == '__main__':
    main()
