"""CB1 item 2: instrument check of the FROZEN read-out v4 (code/readout4.py, unchanged, imported) and of read-out v2
(code/readout2.py, unchanged, imported) on the REAL camera-A return frames of the cube_stacks DEV recordings, against truth.

Convention = bowling's code/reread4.py: reference A = Cam(camera A, t_turn frame) with its DAM4SAM masks, F = Cam(camera A,
t_return frame).rgb; camera / t_turn / t_return from cube/readout_real.json (session B). Truth = "outcome" of cube/pins_p{k}.json
(cube_rows.py / the physics scorer: moved = displacement > 2 cm or tilt > 45 deg, t_turn pose -> t_return pose; role-2 cubes).
H = share of truly moved cubes NOT read STAYED; F = share of truly stayed cubes NOT read STAYED (C26a (i) on real frames); pooled
over cubes; CI = bootstrap over recordings (10,000, default_rng(0)), pooled ratio per resample. Truth does not depend on the
point; only the recording / object set does (+0 and +2: same 108 recordings and 816 cubes; +8: 98 recordings, 739 cubes).
Also: the identical-frame floor (F = A.rgb, the reference read against itself) and per-cube mask statistics (what the read-out
needs: eroded mask >= 15 px, >= 30 % saturated pixels, width).
No generated clip is read. No threshold is changed. Uses cb1_lib (tripwire; DevSeq: never opens the sealed list).

    OMP_NUM_THREADS=2 $B/env/rfr/bin/python code/cb1_instrument.py read  [--limit N]   -> cube/cb1/instrument_objects.json
    OMP_NUM_THREADS=2 $B/env/rfr/bin/python code/cb1_instrument.py stats              -> tables/cb1_instrument.csv, cube/cb1/instrument_summary.json
"""
import csv
import json
import sys
import time

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402

OUT = L.CU + '/cb1/instrument_objects.json'


def cmd_read(limit=0):
    g = L.install()
    sys.path.insert(0, L.E3R); sys.path.insert(0, L.OO + '/code')
    from rfr.gen3c_bridge import scene_memory as sm
    from scipy.ndimage import binary_erosion
    import readout4 as R4
    import readout2 as R2
    fr = L.readout_frames()
    objs = {}
    for k in (0, 2, 8):
        for r in L.pins(k):
            objs.setdefault(r['scene'], set()).add(int(r['object']))
    kept = L.kept()
    assert set(objs) <= set(kept), 'object scene outside the kept DEV recordings'
    old = json.load(open(L.CU + '/readout_real.json'))['pins']
    res, t0 = {}, time.time()
    scenes = sorted(objs)[:limit] if limit else sorted(objs)
    for i, s in enumerate(scenes):
        f = fr[s]; seq = g.Seq(s)
        assert int(f['t_turn']) == seq.frames[int(kept[s]['t_turn_index'])] and int(f['t_return']) == seq.frames[-1], s
        A = sm.Cam(seq, f['camera'], int(f['t_turn'])); Rf = sm.Cam(seq, f['camera'], int(f['t_return']))
        ids = sorted(objs[s])
        t1 = time.time()
        o4, reg4 = R4.read4(Rf.rgb, A, ids); t4 = time.time() - t1
        o2, _ = R2.read(Rf.rgb, A, ids)
        s4, _ = R4.read4(A.rgb, A, ids)            # identical-frame floor
        s2, _ = R2.read(A.rgb, A, ids)
        hA, sA, _ = R2.hsv(A.rgb)
        rec = {}
        for k in ids:
            m = A.ids == k; reg = binary_erosion(m, iterations=2)
            ys, xs = np.nonzero(m)
            st = dict(mask_px=int(m.sum()), eroded_px=int(reg.sum()),
                      sat_share=(float((sA[reg] >= 0.25).mean()) if reg.sum() else None),
                      width_px=(int(xs.max() - xs.min() + 1) if len(xs) else 0), height_px=(int(ys.max() - ys.min() + 1) if len(ys) else 0),
                      ret_mask_px=int((Rf.ids == k).sum()))
            v4 = o4.get(k); v2 = o2.get(k)
            rec[str(k)] = dict(st, v4=(v4['cls'] if v4 else None),
                               v4_num=({n: v4[n] for n in ('s0', 's_best', 'dn', 'tab', 'occ0', 's0_top', 'w', 'h')} if v4 else None),
                               v2=(None if v2 is None else ('STAYED' if v2['stayed'] else 'NOT')), v2_frac=(v2['frac'] if v2 else None),
                               v4_self=(s4[k]['cls'] if k in s4 else None), v2_self=(None if k not in s2 else ('STAYED' if s2[k]['stayed'] else 'NOT')),
                               v1_old=(None if str(k) not in old.get(s, {}) else ('NOT' if old[s][str(k)]['moved'] else 'STAYED')))
        res[s] = dict(camera=f['camera'], t_turn=int(f['t_turn']), t_return=int(f['t_return']), shift4=reg4['shift'], conf4=reg4['conf'],
                      v4_seconds=round(t4, 2), objects=rec)
        print('%3d %s cubes %d v4 %.1f s  elapsed %.0f s' % (i, s[-5:], len(ids), t4, time.time() - t0), flush=True)
    json.dump(dict(what='CB1 instrument check, real camera-A return frames of cube DEV recordings (code/cb1_instrument.py)',
                   readout4='code/readout4.py (unchanged)', readout2='code/readout2.py (unchanged)', recordings=res),
              open(OUT if not limit else OUT.replace('.json', '_limit%d.json' % limit), 'w'), indent=0)


def cmd_stats():
    D = json.load(open(OUT))['recordings']
    rows, summ = [], {}
    for k in (0, 2, 8):
        P = L.pins(k)
        for subset in ('all', 'undecided'):
            sub = [r for r in P if subset == 'all' or r['split'] == 'undecided']
            recs = sorted({r['scene'] for r in sub})
            for ver in ('v4', 'v2', 'v1_old'):
                for common in (False, True):
                    hit, nm, fa, ns, mov, gone = {}, {}, {}, {}, {}, {}
                    n_obj = n_read = 0
                    for r in sub:
                        o = D[r['scene']]['objects'][str(r['object'])]; n_obj += 1
                        c = o[ver]
                        if common and (o['v4'] is None or o['v2'] is None):
                            continue
                        if c is None:
                            continue
                        n_read += 1; s = r['scene']
                        if r['outcome'] > 0:
                            nm[s] = nm.get(s, 0) + 1; hit[s] = hit.get(s, 0) + (c != 'STAYED')
                        else:
                            ns[s] = ns.get(s, 0) + 1; fa[s] = fa.get(s, 0) + (c != 'STAYED')
                            if ver == 'v4':
                                mov[s] = mov.get(s, 0) + (c == 'MOVED'); gone[s] = gone.get(s, 0) + (c == 'GONE_ALTERED')
                    H = L.boot_pooled(recs, hit, nm); F = L.boot_pooled(recs, fa, ns)
                    row = dict(point=k, subset=subset, readout=ver, object_set='readable by v4 AND v2' if common else 'readable by this read-out',
                               n_rec=len(recs), n_cubes=n_obj, n_read=n_read, n_moved=sum(nm.values()), n_stayed=sum(ns.values()),
                               H=round(H[0], 4), H_lo=round(H[1], 4), H_hi=round(H[2], 4), F=round(F[0], 4), F_lo=round(F[1], 4), F_hi=round(F[2], 4))
                    if ver == 'v4':
                        row['stayed_called_MOVED'] = sum(mov.values()); row['stayed_called_GONE'] = sum(gone.values())
                    rows.append(row)
    # identical-frame floor, readable shares, mask statistics (all kept cubes of +0)
    P0 = L.pins(0)
    allo = [D[r['scene']]['objects'][str(r['object'])] for r in P0]
    summ['identical_frame_not_stayed'] = dict(v4=sum(o['v4_self'] not in (None, 'STAYED') for o in allo), v2=sum(o['v2_self'] not in (None, 'STAYED') for o in allo),
                                              v4_read=sum(o['v4_self'] is not None for o in allo), v2_read=sum(o['v2_self'] is not None for o in allo))
    summ['readable'] = dict(n=len(allo), v4=sum(o['v4'] is not None for o in allo), v2=sum(o['v2'] is not None for o in allo),
                            v1_old=sum(o['v1_old'] is not None for o in allo),
                            skip_eroded_lt15=sum(o['eroded_px'] < 15 for o in allo),
                            skip_saturation=sum(o['eroded_px'] >= 15 and (o['sat_share'] or 0) < 0.3 for o in allo),
                            not_in_mask_at_t_turn=sum(o['mask_px'] == 0 for o in allo))
    w = np.array([o['width_px'] for o in allo if o['mask_px'] > 0]); a = np.array([o['eroded_px'] for o in allo if o['mask_px'] > 0])
    summ['mask_width_px_quartiles'] = [float(x) for x in np.percentile(w, [5, 25, 50, 75, 95])]
    summ['eroded_area_px_quartiles'] = [float(x) for x in np.percentile(a, [5, 25, 50, 75, 95])]
    summ['sat_share_quartiles'] = [float(x) for x in np.percentile([o['sat_share'] for o in allo if o['sat_share'] is not None], [5, 25, 50, 75, 95])]
    summ['v4_class_counts_truth'] = {}
    for r, o in zip(P0, allo):
        key = ('moved' if r['outcome'] > 0 else 'stayed') + ':' + str(o['v4'])
        summ['v4_class_counts_truth'][key] = summ['v4_class_counts_truth'].get(key, 0) + 1
    summ['v4_seconds_per_recording_median'] = float(np.median([d['v4_seconds'] for d in D.values()]))
    summ['registration_shift_nonzero'] = sum(d['shift4'] != [0, 0] for d in D.values())
    summ['rows'] = rows
    with open(L.OO + '/tables/cb1_instrument.csv', 'w', newline='') as fh:
        keys = list(rows[0].keys()) + ['stayed_called_MOVED', 'stayed_called_GONE']
        keys = list(dict.fromkeys(keys))
        wri = csv.DictWriter(fh, fieldnames=keys); wri.writeheader(); [wri.writerow(r) for r in rows]
    json.dump(summ, open(L.CU + '/cb1/instrument_summary.json', 'w'), indent=1)
    for r in rows:
        if r['object_set'].startswith('readable by this'):
            print('%+d %-9s %-6s rec %3d cubes %3d read %3d (m %3d / s %3d)  H %.3f [%.3f, %.3f]  F %.3f [%.3f, %.3f]' % (
                r['point'], r['subset'], r['readout'], r['n_rec'], r['n_cubes'], r['n_read'], r['n_moved'], r['n_stayed'],
                r['H'], r['H_lo'], r['H_hi'], r['F'], r['F_lo'], r['F_hi']))
    print(json.dumps({k: v for k, v in summ.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'read':
        cmd_read(int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else 0)
    else:
        cmd_stats()
