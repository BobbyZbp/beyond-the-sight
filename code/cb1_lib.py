"""CB1 (cards/CB1_builder_cube_rows.md): shared guard for every CB1 script and launcher. New file; changes nothing else.

1. TRIPWIRE: a sys.addaudithook that raises PermissionError on ANY file open whose path contains 'SEALED' or the oov2/TEST
   folder (so the sealed cube test list, the TEST folder and anything named like them cannot be opened by this process, whatever
   library does the opening).
2. DevSeq: gs_cache.Seq for cube_stacks DEV recordings that checks membership in oov2/cube/split_dev.txt ONLY. The original
   gs_cache.Seq.__init__ opens oov2/cube/split_test_SEALED.txt for every cube id (to assert disjointness), which card CB1 forbids.
   install() replaces gs_cache.Seq by DevSeq in this process, so r_film / scene_memory / e3_curve.real_frames / sys_infer.control
   (all of which call g.Seq) never touch the sealed list. Bowling ids are refused (CB1 works on cubes only).
3. cube facts: dev list, kept recordings, frames of the cube read-out (cube/readout_real.json, written 2026-12-10).
"""
import json
import sys
from pathlib import Path

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
CU = OO + '/cube'
SRC = B + '/deps/code/released-from-rest/src'
E3R = B + '/deps/code/released-from-rest/results/render_test/e3_readout'
CONV = Path(B + '/data/gs_physics/converted')
PROC = Path(B + '/data/gs_physics/processed_data')
_BAD = ('SEALED', '/oov2/TEST', 'oov2/TEST/')


def _hook(event, args):
    if event == 'open' and args:
        p = args[0]
        if isinstance(p, (str, bytes, Path)):
            s = p.decode() if isinstance(p, bytes) else str(p)
            if any(b in s for b in _BAD):
                raise PermissionError('CB1 tripwire: refused to open %s' % s)


_installed = False


def tripwire():
    global _installed
    if not _installed:
        sys.addaudithook(_hook); _installed = True


def dev_list():
    return [l.strip() for l in open(CU + '/split_dev.txt') if l.strip()]


DEV = None


def install():
    """tripwire + replace gs_cache.Seq by DevSeq (call before importing r_film / scene_memory users)."""
    global DEV
    tripwire()
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from rfr.gen3c_bridge import gs_cache as g
    if getattr(g.Seq, '_cb1', False):
        return g
    DEV = set(dev_list())
    Orig = g.Seq

    class DevSeq(Orig):
        _cb1 = True

        def __init__(self, scene_id):                     # body of gs_cache.Seq.__init__ without the sealed-list read
            import os
            if not scene_id.startswith('cube_stacks/') or scene_id not in DEV:
                raise PermissionError(f'{scene_id}: CB1 DevSeq serves cube_stacks DEV recordings only')
            self.id = scene_id
            z = np.load(g.CONVERTED / f'{scene_id}.npz', allow_pickle=False)
            self.meta = json.loads((g.CONVERTED / f'{scene_id}.json').read_text())
            self.frames = [int(f) for f in z['frames']]
            self.T_rel, self.valid = z['T_rel'], z['valid']
            self.object_ids = [int(i) for i in z['object_ids']]
            self.types = {o['id']: o['type'] for o in self.meta['objects']}
            assert os.environ.get('RFR_INPUT_FIXES', '0') != '1', 'CB1: input fixes are bowling-only'
            self.sizes = {o['id']: o['size_m'] for o in self.meta['objects']}
            self.dir = g.PROCESSED / scene_id
            cam = json.loads((self.dir / 'camera_meta.json').read_text())
            self.cam_ids = [str(c) for c in cam['cam_id']]
            a = self.cam_ids.index(sorted(self.cam_ids)[0])
            self.cam_a, self.cam_a_index = self.cam_ids[a], a
            self.K_all, self.w2c_all = np.asarray(cam['k'], float), np.asarray(cam['w2c'], float)
            self.K, self.w2c = self.K_all[a], self.w2c_all[a]
            self.h, self.w = int(cam['h']), int(cam['w'])

    g.Seq = DevSeq
    return g


def kept():
    """kept DEV recordings (cube/tturn_dev.json, harness t_turn): scene -> row."""
    tt = json.load(open(CU + '/tturn_dev.json'))['rows']
    dev = set(dev_list())
    return {r['scene']: r for r in tt if r['excluded'] is None and r['scene'] in dev}


def readout_frames():
    """cube/readout_real.json frames: scene -> camera (A), t_turn frame, t_return frame (session B, 2026-12-10)."""
    return json.load(open(CU + '/readout_real.json'))['frames']


def pins(point):
    return json.load(open(CU + '/pins_p%d.json' % point))


def boot_pooled(rec_ids, num, den, n=10000):
    """pooled ratio sum(num)/sum(den) with a bootstrap over recordings (n resamples, numpy default_rng(0)), ratio per resample.
    num, den: dict recording -> counts. Returns (value, lo, hi)."""
    rec = list(rec_ids)
    a = np.array([num.get(r, 0) for r in rec], float); b = np.array([den.get(r, 0) for r in rec], float)
    v = a.sum() / b.sum() if b.sum() else float('nan')
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(rec), size=(n, len(rec)))
    A, Bb = a[idx].sum(1), b[idx].sum(1)
    r = np.where(Bb > 0, A / np.where(Bb > 0, Bb, 1), np.nan)
    return float(v), float(np.nanquantile(r, 0.025)), float(np.nanquantile(r, 0.975))
