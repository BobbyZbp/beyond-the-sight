"""CB2 item 2: TIER0_GT_CUBE = scene-memory renders of the GROUND-TRUTH return state, all kept cube DEV recordings, points +0/+2/+8
(the CB1 path of code/cb1_t0_cube.py: Memory.picture called directly, Film's pin/ball type filter bypassed, RFR_SM_CONTACT=0,
RFR_SM_ASSETS empty; decision.md C41 (c)). As bowling's t0_batch.py: per (recording, point) the memory is written ONCE at the
point's LOOK END (t_turn + k annotated frames) from frames up to the look end only, and the picture at camera A / t_return is
drawn with state[k] = seq.move(k, look_end, t_return) (converted labels) for every object labelled at both frames.
Leak guard (checked per unit and logged in meta.json): every (camera, frame) view held by the memory has frame <= look end, and
the memory's t_turn equals the look end. One process, units in order: the R-C6 G2 sample (indices 6, 16, ..., 96 of the sorted
108 kept) at +0 and +8 first, then all recordings at +0, +2, +8. Resumable (an existing render.png is skipped).

    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/rfr/bin/python code/cb1_t0_batch.py [--g2-only]
Output: cube/cb1/t0gt/p<k>/<scene __>/{render.png, meta.json}; progress cube/cb1/t0gt/progress.log
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402

OUT = Path(L.CU + '/cb1/t0gt')
G2IDX = list(range(6, 97, 10))


def units():
    kept = sorted(L.kept())
    g2 = [kept[i] for i in G2IDX]
    us = [(s, p) for p in (0, 8) for s in g2]
    us += [(s, p) for p in (0, 2, 8) for s in kept if (s, p) not in us]
    return us, g2


def list_todo():
    """RUN13: --list prints the units still without render.png (scene:point, one per line), renders nothing, writes nothing."""
    g = L.install()
    kept = L.kept()
    us, _ = units()
    for s, p in us:
        t = int(kept[s]['t_turn_index'])
        if t + p >= len(g.Seq(s).frames) - 1:
            continue
        if not (OUT / ('p%d' % p) / s.replace('/', '__') / 'render.png').exists():
            print('%s:%d' % (s.split('/')[-1], p))


def main():
    L.tripwire()
    if '--list' in sys.argv:
        return list_todo()
    import g2_render_gt as G2R
    kept = L.kept()
    G2R.set_env(sorted(kept)[0])
    empty = OUT / '_assets_empty'; empty.mkdir(parents=True, exist_ok=True)
    os.environ.update(RFR_SM_ASSETS=str(empty), RFR_INPUT_FIXES='0', OMP_NUM_THREADS='2', RFR_SM_CONTACT='0')
    g = L.install()
    from rfr.gen3c_bridge import scene_memory as sm
    from PIL import Image
    us, g2 = units()
    if '--g2-only' in sys.argv:
        us = [u for u in us if u[0] in g2 and u[1] in (0, 8)]
    log = open(OUT / 'progress.log', 'a')
    # CB3: units listed in CB1_SKIP ("scene_00129:0,..."), e.g. a unit whose memory build gets the process SIGKILLed (exit 137) on
    # the login node, are skipped and logged (never silently): they stay without render.png and are reported as missing.
    skip = {tuple(x.split(':')) for x in os.environ.get('CB1_SKIP', '').split(',') if ':' in x}
    # RUN13: CB1_ONLY ("scene_00129:0,...") restricts this process to the listed units (one unit per process in jobs/bts_cubet0.sh);
    # such a process writes no DONE line (the job script writes it when every unit has been tried).
    only = {tuple(x.split(':')) for x in os.environ.get('CB1_ONLY', '').split(',') if ':' in x}
    if only:
        us = [u for u in us if (u[0].split('/')[-1], str(u[1])) in only]
    for s, p in us:
        if (s.split('/')[-1], str(p)) in skip:
            log.write('%s SKIP p%d %s (CB1_SKIP)\n' % (time.strftime('%H:%M:%S'), p, s[-5:])); log.flush()
            continue
        r = kept[s]; seq = g.Seq(s)
        t = int(r['t_turn_index'])
        if t + p >= len(seq.frames) - 1:
            continue
        od = OUT / ('p%d' % p) / s.replace('/', '__')
        if (od / 'render.png').exists():
            continue
        od.mkdir(parents=True, exist_ok=True)
        fr = L.readout_frames()[s]; cam, tr = fr['camera'], int(fr['t_return'])
        le = seq.frames[t + p]
        t0 = time.time(); M = sm.Memory(seq, le).write(); ti = time.time() - t0
        vf = sorted({int(k[1]) for k in M.views})
        assert M.t_turn == le and max(vf) <= le, ('LEAK', s, p, le, vf)
        i0, i1 = seq.frames.index(le), seq.frames.index(tr)
        state = {k: seq.move(k, le, tr) for c, k in enumerate(seq.object_ids) if seq.valid[i0, c] and seq.valid[i1, c]}
        t1 = time.time(); img, prov, obj, _ = M.picture(state, cam); td = time.time() - t1
        Image.fromarray(img).save(od / 'render.tmp.png'); os.replace(od / 'render.tmp.png', od / 'render.png')
        json.dump(dict(scene=s, point=p, camera=cam, look_end=le, t_return=tr, memory_t_turn=int(M.t_turn), memory_view_frames=vf,
                       leak_check='all memory views at frames <= look_end: PASS', state_objects=sorted(int(k) for k in state),
                       init_s=round(ti, 1), draw_s=round(td, 1), g2_sample=s in g2, path='CB1 (Memory.picture direct, CONTACT=0)'),
                  open(od / 'meta.json', 'w'), indent=1)
        log.write('%s p%d %s init %.0f draw %.0f\n' % (time.strftime('%H:%M:%S'), p, s[-5:], ti, td)); log.flush()
        del M; gc.collect()
    if only:
        return
    log.write('%s DONE %s\n' % (time.strftime('%H:%M:%S'), '--g2-only' if '--g2-only' in sys.argv else 'all')); log.flush()


if __name__ == '__main__':
    main()
