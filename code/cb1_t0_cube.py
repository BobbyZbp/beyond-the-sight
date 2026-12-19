"""CB1 item 3a: can the scene-memory renderer (Tier 0; the G2 / t0_batch path, methods/renderer_notes.md) draw cube_stacks
recordings from their GROUND-TRUTH states? Smoke test on 3 DEV recordings, one process, CPU.

Recordings (rule fixed before any picture was drawn): indices 0, 10, 20 of the sorted list of the 108 kept cube DEV
recordings (the C1 demo rule "every tenth from the first", first three).

Why not r_film.Film as t0_batch.py calls it: Film.state() keeps only objects of type "pin" or "ball" (r_film.py, state());
every cube_stacks object is type "cube" or "other", so Film.draw(GT poses) returns the unmoved memory = the t_turn frame
(checked below as picture "film_path"). This script therefore calls the SAME memory (scene_memory.Memory(seq, t_turn).write(),
same RFR_SM_* environment as g2_render_gt.set_env, i.e. rider_draw.sh v44) and its picture(state, camera) directly with the
ground-truth motions state[k] = seq.move(k, t_turn, t_return) (converted labels, T_rel) for EVERY object with a label at both
frames (cubes, the moving cube and the type-"other" pusher). Differences from bowling's path (logged as variant CB1-T0-CUBE):
no Film type filter; RFR_SM_ASSETS = an empty folder (bowling's stub turns object 1 into a pin; on cubes object 1 is a cube);
class shapes are never used (no pin / ball). Memory = frames up to t_turn only (the +0 look; memory pixels never come from a
later frame).
G2-style check (smoke only, no verdict): read-out v4 (unchanged) on the render and on the real return frame, reference =
camera A t_turn frame and masks (cube/readout_real.json), against truth (cube/pins_p0.json outcome): agreement with truth,
render vs real call agreement, and a pixel check that truly moved cubes changed in the render.

    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/rfr/bin/python code/cb1_t0_cube.py <index 0|10|20>   -> cube/cb1/t0/<scene>/...
    ... cb1_t0_cube.py score                                                                -> cube/cb1/t0/smoke_summary.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402

T0D = Path(L.CU + '/cb1/t0')
PICK = (0, 10, 20)


def scenes3():
    k = sorted(L.kept())
    return [k[i] for i in PICK]


def cmd_render(idx):
    sc = sorted(L.kept())[idx]
    assert idx in PICK
    L.tripwire()
    import g2_render_gt as G2R
    G2R.set_env(sc)
    empty = T0D / '_assets_empty'; empty.mkdir(parents=True, exist_ok=True)
    os.environ['RFR_SM_ASSETS'] = str(empty)
    os.environ['RFR_INPUT_FIXES'] = '0'; os.environ['OMP_NUM_THREADS'] = '2'
    # variant v2 (logged): the contact shadow "ao" is computed from the class shapes' spheres (_ao_spheres: pins / ball only);
    # with no pin or ball it is empty and picture() fails in _ao_k (v1, rider env unchanged: IndexError). Off for cubes.
    os.environ['RFR_SM_CONTACT'] = '0'
    for kv in [a for a in sys.argv[2:] if '=' in a]:          # further logged variants: KEY=VALUE environment overrides
        k_, v_ = kv.split('=', 1); os.environ[k_] = v_
    g = L.install()
    from rfr.gen3c_bridge import scene_memory as sm
    from PIL import Image
    fr = L.readout_frames()[sc]; cam, tt, tr = fr['camera'], int(fr['t_turn']), int(fr['t_return'])
    seq = g.Seq(sc)
    out = T0D / sc.split('/')[-1]; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); M = sm.Memory(seq, tt).write(); t_init = time.time() - t0
    i0, i1 = seq.frames.index(tt), seq.frames.index(tr)
    state, skipped = {}, []
    for c, k in enumerate(seq.object_ids):
        if bool(seq.valid[i0, c]) and bool(seq.valid[i1, c]):
            state[k] = seq.move(k, tt, tr)
        else:
            skipped.append(k)
    film_state = {k: T for k, T in state.items() if seq.types.get(k) in ('pin', 'ball')}   # what Film.state would keep
    times = {}
    t1 = time.time(); img_f, prov_f, obj_f, _ = M.picture(film_state, cam); times['film_path'] = time.time() - t1
    t1 = time.time(); img, prov, obj, _ = M.picture(state, cam); times['gt'] = time.time() - t1
    Image.fromarray(img).save(out / 'render_return_gt.png')
    Image.fromarray(img_f).save(out / 'render_return_filmpath.png')
    Image.fromarray((np.isin(prov, [sm.SEEN, sm.SEEN_MOVED, sm.SEEN_OTHER]) * 255).astype(np.uint8)).save(out / 'render_return_gt_seen.png')
    np.save(out / 'render_return_gt_obj.npy', obj.astype(np.int16))
    A = sm.Cam(seq, cam, tt)
    rec = dict(scene=sc, index=idx, camera=cam, t_turn=tt, t_return=tr, init_s=round(t_init, 1), draw_s={k: round(v, 1) for k, v in times.items()},
               types={str(k): seq.types.get(k) for k in seq.object_ids}, objects_in_memory=sorted(int(k) for k in M.objects),
               state_objects=sorted(int(k) for k in state), skipped_no_label=skipped, film_path_objects=sorted(int(k) for k in film_state),
               film_path_max_absdiff_vs_t_turn_frame=int(np.abs(img_f.astype(int) - A.rgb.astype(int)).max()),
               unmoved_by_outcome_rule=[int(k) for k in getattr(M, 'unmoved', [])],
               env={k: v for k, v in os.environ.items() if k.startswith('RFR_')})
    json.dump(rec, open(out / 'render_meta.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != 'env'}), flush=True)


def cmd_score():
    g = L.install()
    sys.path.insert(0, L.E3R)
    from rfr.gen3c_bridge import scene_memory as sm
    import readout4 as R4
    from PIL import Image
    truth = {(r['scene'], int(r['object'])): int(r['outcome']) for r in L.pins(0)}
    rows = []
    for sc in scenes3():
        d = T0D / sc.split('/')[-1]
        if not (d / 'render_return_gt.png').exists():
            continue
        fr = L.readout_frames()[sc]; seq = g.Seq(sc)
        A = sm.Cam(seq, fr['camera'], int(fr['t_turn'])); Rf = sm.Cam(seq, fr['camera'], int(fr['t_return']))
        G = np.array(Image.open(d / 'render_return_gt.png'))[..., :3]
        Fp = np.array(Image.open(d / 'render_return_filmpath.png'))[..., :3]
        ids = sorted(k for (s, k) in truth if s == sc)
        o_r, _ = R4.read4(G, A, ids); o_real, _ = R4.read4(Rf.rgb, A, ids); o_f, _ = R4.read4(Fp, A, ids)
        for k in ids:
            m = A.ids == k
            ch = float(np.abs(G[m].astype(int) - A.rgb[m].astype(int)).mean()) if m.any() else None
            rows.append(dict(scene=sc, object=k, truth=truth[(sc, k)], render=o_r.get(k, {}).get('cls'), real=o_real.get(k, {}).get('cls'),
                             filmpath=o_f.get(k, {}).get('cls'), mean_absdiff_in_t_turn_mask=None if ch is None else round(ch, 1)))
    ok = [r for r in rows if r['render'] and r['real']]
    ns = lambda c: int(c != 'STAYED')
    summ = dict(note='SMOKE TEST ONLY (3 recordings); not G2, no verdict', recordings=sorted({r['scene'] for r in rows}), objects=len(rows), read_both=len(ok),
                agree_truth_render=float(np.mean([ns(r['render']) == r['truth'] for r in ok])) if ok else None,
                agree_truth_real=float(np.mean([ns(r['real']) == r['truth'] for r in ok])) if ok else None,
                render_vs_real_agree=float(np.mean([ns(r['render']) == ns(r['real']) for r in ok])) if ok else None,
                filmpath_not_stayed=sum(ns(r['filmpath']) for r in rows if r['filmpath']),
                moved_cubes_pixel_change_mean=float(np.mean([r['mean_absdiff_in_t_turn_mask'] for r in rows if r['truth'] and r['mean_absdiff_in_t_turn_mask'] is not None] or [np.nan])),
                stayed_cubes_pixel_change_mean=float(np.mean([r['mean_absdiff_in_t_turn_mask'] for r in rows if not r['truth'] and r['mean_absdiff_in_t_turn_mask'] is not None] or [np.nan])),
                rows=rows)
    json.dump(summ, open(T0D / 'smoke_summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'rows'}, indent=1))
    for r in rows:
        print(r)


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        cmd_score()
    else:
        cmd_render(int(sys.argv[1]))
