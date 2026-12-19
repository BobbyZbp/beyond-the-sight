"""DK1 (cards/DK1_renderer_demo_kit_v1.md) steps 1b-2: Tier 0 videos with the SYS-M futures (decision C29). Derived from
code/t0_demo2.py (imported, unchanged: common(), inset(), fresh(), encode(); same scene-memory renderer, same minimal export of
code/t0_batch.py, same slow-motion rule v2b). New files only, under demo/dk1/.

    python dk1_demo.py traj <scene> <point>     draw every missing trajectory picture of this unit with ONE memory build:
        SYS-M futures 2-4 (demo/dk1/traj rows 1-3) -> demo/dk1/_traj/SYSM/p{k}/s{1,2,3}/<scene>/<frame>.png;
        SYS_A0 s0 (= SYS-M future 1) and NAIVE s0 -> reused from demo/tier0_v2/_traj when there, else drawn to demo/dk1/_traj/<ROW>/...
    python dk1_demo.py video <scene> <point>    composite real | frozen memory | base video model | naive physics | ours, and the five
        column videos cut from the same frames -> demo/dk1/videos/<scene>_p{k}.mp4, <scene>_p{k}_col<i>_<name>.mp4, <scene>_p{k}.json
    python dk1_demo.py futures <scene> <point>  real | SYS-M futures 1-4 -> demo/dk1/videos/<scene>_p{k}_futures_sysm.mp4 (+ .json)
Marks (state level, no read-out): per scored pin, the column's moved / stayed state (from the npz moved-vectors) against the truth
(T2/scores/pins_p{k}.json, FROZEN outcome, as t0_demo2). Frozen memory and base video model have no state here: no marks.
Futures labels: group mass (npz mass_norm) and whether the future's moved-vector equals the true joint outcome (A6 definition:
features_A0 y on the scored pin set sys_belief2.video_set; truth is never used to choose futures).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
OUT = OO + '/demo/dk1'
V2 = OO + '/demo/tier0_v2'
sys.path.insert(0, OO + '/code')
import t0_demo as D    # noqa: E402
import t0_demo2 as T2  # noqa: E402

COLS = ['real', 'frozen memory', 'base video model\n(VACE-1.3B, seed 0, read-out frame)', 'naive physics',
        'ours: scene-memory render of a\nsampled state (no video model)']   # DK2 / C42 (1) on-screen headers
SHORT = ['real', 'frozen', 'basevideo', 'naive', 'ours']


def full(sc):
    return sc if '/' in sc else 'bowling/train/' + sc


def tpic(row, p, s, sc, f, for_write=False):
    rel = Path(row) / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / ('%05d.png' % f)
    old = Path(V2) / '_traj' / rel
    if row in ('SYS_A0', 'NAIVE') and s == 0 and (old.parent.exists() and not for_write or old.exists()):
        return old
    return Path(OUT) / '_traj' / rel


def trajfile(sc, p):
    return Path(OUT) / 'traj' / ('p%d' % p) / ('%s_traj.npz' % T2.item(sc, p))


def cmd_traj(sc, p):
    import t0_batch as TB
    p = int(p)
    it = TB.item_paths(sc, p); look = [int(f) for f in np.load(it['seen'])['frames']]; tt = look[-1]
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames'][sc]; cam = rr['camera']
    ed = Path(TB.T0) / '_export' / ('p%d' % p) / sc.split('/')[-1]
    assert (ed / 'look' / 'true.json').exists(), 'no t0_batch export'
    assert json.load(open(ed / 'look' / 'turn.json'))['t_turn'] == tt
    oids = json.load(open(ed / 'look' / 'true.json'))['object_ids']
    z = np.load(trajfile(sc, p)); frs = [int(x) for x in z['frames']]
    assert z['position'].shape[2] == len(oids)
    rows = [('SYS_A0', 0, 0), ('SYSM', 1, 1), ('SYSM', 2, 2), ('SYSM', 3, 3), ('NAIVE', 0, 4)]
    jobs = []
    for row, s, r in rows:
        if row in ('SYS_A0', 'NAIVE'):
            od = Path(V2) / '_traj' / row / ('p%d' % p) / 's0' / sc.replace('/', '__')
            if od.exists():
                assert all((od / ('%05d.png' % fr)).exists() for fr in frs if fr >= tt), ('incomplete cache', od)
                continue
        for i, fr in enumerate(frs):
            if fr < tt:
                continue
            o = Path(OUT) / '_traj' / row / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / ('%05d.png' % fr)
            if not o.exists():
                jobs.append((o, {oids[k]: [*map(float, z['position'][r, i, k]), *map(float, z['quaternion'][r, i, k])] for k in range(len(oids))}))
    if not jobs:
        print('nothing to draw', sc, p); return
    import g2_render_gt as G2R
    G2R.set_env(sc)
    os.environ['RFR_SM_ASSETS'] = str(Path(TB.T0) / '_assets_stub' / ('scene_' + sc.split('/')[-1][-5:]))
    from rfr.gen3c_bridge import r_film
    t0 = time.time(); F = r_film.Film(str(ed), 'look'); ti = time.time() - t0; ts = []
    for o, poses in jobs:
        o.parent.mkdir(parents=True, exist_ok=True)
        t1 = time.time(); img, seen, obj = F.draw(poses, cam); ts.append(time.time() - t1)
        tmp = o.with_name(o.stem + '.tmp.png'); Image.fromarray(img).save(tmp); os.replace(tmp, o)
    print(sc, p, 'init %.0f s, %d pictures, median %.1f s' % (ti, len(ts), float(np.median(ts))), flush=True)
    with open(Path(OUT) / '_traj' / 'timing.jsonl', 'a') as fh:
        fh.write(json.dumps(dict(scene=sc, point=p, init_s=round(ti, 1), n=len(ts), draw_s=[round(x, 2) for x in ts])) + '\n')


def states(sc, p):
    """moved-vectors (object id -> 0/1) of SYS-M futures 1-4 (future 1 = ours, SYS sample 0) and NAIVE sample 0, from the npz files."""
    import egb as E
    import cmr as C
    it = E.items_for(p)[sc]
    zm = np.load(OO + '/sys/belief3/SYSM/p%d/%s_K4.npz' % (p, it['item']))
    objs = [int(o) for o in zm['objects']]
    fut = [{objs[j]: int(zm['moved'][f, j]) for j in range(len(objs))} for f in range(4)]
    rs = [r for r in json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % p))['rows'] if r['scene'] == sc]
    assert [int(r['object']) for r in rs] == objs
    d0 = C.prep_item(it, rs, 'A0'); N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5
    assert all((M[int(m)] == zm['moved'][f].astype(bool)).all() for f, m in enumerate(zm['member_index']))
    zn = np.load(OO + '/sys/naive/p%d/%s_K4.npz' % (p, it['item']))
    nv = {objs[j]: int(M[int(zn['member_index'][0]), j]) for j in range(len(objs))}
    return dict(item=it['item'], objects=objs, futures=fut, naive0=nv, member_index=[int(x) for x in zm['member_index']],
                naive_member=int(zn['member_index'][0]), mass_norm=[float(x) for x in zm['mass_norm']],
                group_mass=[float(x) for x in zm['group_mass']], fill=bool(zm['fill']))


def truth_a6(sc, p, objs):
    """A6 definition (code/sys_belief_m.py demo_json): y of features_A0 on the scored pin set (sys_belief2.video_set)."""
    import sys_belief2 as S2
    rs = [r for r in json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % p))['rows'] if r['scene'] == sc]
    vset = S2.video_set(p)
    return {int(r['object']): int(r['y']) for r in rs if (sc, int(r['object'])) in vset}


def strip(lines, color=(0, 0, 0)):
    im = Image.new('RGB', (D.PW, D.MARK_H), (255, 255, 255)); d = ImageDraw.Draw(im)
    for i, (t, c) in enumerate(lines):
        d.text((4, 2 + i * 15), t, fill=c or color, font=D.font(13))
    return im


def frame_img2(cols, phase, mk=None, note=''):
    """DK2 (C42 (1)): t0_demo.frame_img with two-line headers (font 15) so the full renderer / model labels fit a panel."""
    th = 40
    W = D.PW * len(cols); im = Image.new('RGB', (W, th + D.PH + D.MARK_H + 24), (255, 255, 255)); d = ImageDraw.Draw(im)
    for i, (t, p) in enumerate(cols):
        ls = t.split('\n'); f = D.font(18 if len(ls) == 1 else 15)
        for j, l in enumerate(ls):
            w = d.textlength(l, font=f); d.text((i * D.PW + (D.PW - w) / 2, (8 if len(ls) == 1 else 2) + j * 18), l, fill=(0, 0, 0), font=f)
        im.paste(p, (i * D.PW, th))
        if mk and mk[i] is not None:
            im.paste(mk[i], (i * D.PW, th + D.PH))
    d.text((6, th + D.PH + D.MARK_H + 3), phase + ('   ' + note if note else ''), fill=(60, 60, 60), font=D.font(15))
    return im


D.frame_img = frame_img2


def one_col(col, phase, mk, note):
    """DK2: single-column frame; the phase and the note each get their own line (v1 clipped the note at single-column width)."""
    a = D.frame_img([col], phase, mk=[mk] if mk is not None else None)
    im = Image.new('RGB', (a.width, a.height + 20), (255, 255, 255)); im.paste(a, (0, 0))
    if note:
        ImageDraw.Draw(im).text((6, a.height - 2), note, fill=(60, 60, 60), font=D.font(13))
    return im


def emitter(tds):
    n = [0]

    def emit(ims, times):
        for _ in range(times):
            for td, im in zip(tds, ims):
                im.save(td / ('%05d.png' % n[0]))
            n[0] += 1
    return emit, n


def cmd_video(sc, p):
    p = int(p); C = T2.common(sc, p); look, tr, short = C['look'], C['tr'], C['short']
    vd = Path(OUT) / 'videos_v2'; vd.mkdir(parents=True, exist_ok=True)   # DK2: kit v2 videos (C42 headers)
    mp4 = vd / ('%s_p%d.mp4' % (short, p)); js = vd / ('%s_p%d.json' % (short, p))
    if mp4.exists():
        sys.exit('%s exists' % mp4)
    need = [tpic(r, p, 0, sc, f) for r in ('NAIVE', 'SYS_A0') for f in range(look[-1], tr + 1)]
    miss = [str(x) for x in need if not x.exists()]
    if miss:
        sys.exit('missing %d trajectory pictures, e.g. %s' % (len(miss), miss[0]))
    st = states(sc, p); truth = C['truth']
    vid = Path(OO) / 'jobs/run_video/clips' / ('p%d' % p) / sc.replace('/', '__') / 'seed0'
    meta = json.load(open(vid / 'meta.json')); assert int(meta['seed']) == 0 and not meta.get('lora')
    frozen = C['rgb'](look[-1]); real_ret = C['rgb'](tr)
    gens = [(COLS[1], frozen), (COLS[2], np.array(Image.open(vid / 'readout_frame.png'))[..., :3]),
            (COLS[3], np.array(Image.open(tpic('NAIVE', p, 0, sc, tr)))[..., :3]), (COLS[4], np.array(Image.open(tpic('SYS_A0', p, 0, sc, tr)))[..., :3])]
    ids = sorted(truth)
    calls = {'naive physics': {k: st['naive0'][k] for k in ids if k in st['naive0']}, 'ours': {k: st['futures'][0][k] for k in ids if k in st['futures'][0]}}
    tds = [T2.fresh(Path(OUT) / '_frames_v2' /('%s_p%d' % (short, p)))] + [T2.fresh(Path(OUT) / '_frames_v2' /('%s_p%d_c%d' % (short, p, i))) for i in range(5)]
    emit, n = emitter(tds)

    def put(cols, phase, mk=None, note='', times=1):
        ims = [D.frame_img(cols, phase, mk=mk, note=note)]
        for i in range(5):
            ims.append(one_col(cols[i], phase.split(';')[0][:48], mk[i] if mk else None, note))
        emit(ims, times)
    for f in look:
        P = D.panel(C['rgb'](f)); put([(c, P) for c in COLS], 'phase 1: look (frame %d)' % f, note='slowed 4x' if C['rep'](f) > 1 else '', times=C['rep'](f))
    fz = T2.inset(frozen, 'belief: frozen memory')
    for f in range(look[-1] + 1, tr):
        cols = [('real (ground truth, not seen)', D.panel(C['rgb'](f))), ('frozen memory', fz), (COLS[2], D.dark('camera away (clip not shown)')),
                ('naive physics', T2.inset(Image.open(tpic('NAIVE', p, 0, sc, f)), 'belief: naive physics, sample 0')),
                (COLS[4], T2.inset(Image.open(tpic('SYS_A0', p, 0, sc, f)), 'belief: ours (scene-memory render, sample 0)'))]
        put(cols, 'phase 2: camera away (frame %d); insets = what each system believes, not seen by the camera' % f,
            note='slowed 4x' if C['rep'](f) > 1 else '', times=C['rep'](f))
    tm = ','.join(str(k) for k in ids if truth[k]) or 'none'
    mk = [strip([('true moved pins: %s' % tm, None), ('(labels, frozen outcome)', (90, 90, 90))]),
          strip([('no state: not marked', (120, 120, 120))]), strip([('one held read-out frame of the clip', (120, 120, 120)), ('no state: not marked', (120, 120, 120))]),
          D.marks(calls['naive physics'], truth), D.marks(calls['ours'], truth)]
    put([('real (return frame)', D.panel(real_ret))] + [(c, D.panel(im)) for c, im in gens], 'phase 3: camera returns (frame %d)' % tr,
        mk=mk, note='marks: sampled state vs truth (not the picture)', times=60)
    outs = [mp4] + [vd / ('%s_p%d_col%d_%s.mp4' % (short, p, i + 1, SHORT[i])) for i in range(5)]
    for td, o in zip(tds, outs):
        T2.encode(td, o)
    json.dump(dict(scene=sc, point=p, look=list(look), t_return=tr, camera=C['cam'], slow_rule='v2b', slow_factor=4, gt_contact_frame=C['gt_contact'],
                   slowed_frames=C['contact'], video_frames=n[0], fps=30, files=[o.name for o in outs], mp4_bytes={o.name: o.stat().st_size for o in outs},
                   truth_T2_frozen=truth, state_calls=calls, sources=dict(ours='sys/belief3/SYS sample 0 = sys/belief3/SYSM future 1 (member %d)' % st['member_index'][0],
                   naive='sys/naive sample 0 (member %d)' % st['naive_member'], base_video=str(vid), pictures=[str(tpic('SYS_A0', p, 0, sc, tr).parent), str(tpic('NAIVE', p, 0, sc, tr).parent)])),
              open(js, 'w'), indent=1, default=int)
    print(mp4, n[0], 'frames', flush=True)


def cmd_futures(sc, p):
    p = int(p); C = T2.common(sc, p); look, tr, short = C['look'], C['tr'], C['short']
    vd = Path(OUT) / 'videos_v2'; vd.mkdir(parents=True, exist_ok=True)   # DK2: kit v2 videos (C42 headers)
    mp4 = vd / ('%s_p%d_futures_sysm.mp4' % (short, p)); js = vd / ('%s_p%d_futures_sysm.json' % (short, p))
    if mp4.exists():
        sys.exit('%s exists' % mp4)
    src = [('SYS_A0', 0)] + [('SYSM', s) for s in (1, 2, 3)]
    miss = [(r, s, f) for r, s in src for f in range(look[-1], tr + 1) if not tpic(r, p, s, sc, f).exists()]
    if miss:
        sys.exit('missing %d trajectory pictures, e.g. %s' % (len(miss), miss[0]))
    st = states(sc, p); ya = truth_a6(sc, p, st['objects'])
    eq = [all(st['futures'][f][o] == y for o, y in ya.items()) for f in range(4)]
    tit = ['real'] + ['ours, future %d (mass %.2f)\nscene-memory render (no video model)' % (f + 1, st['mass_norm'][f]) for f in range(4)]
    td = T2.fresh(Path(OUT) / '_frames_v2' /('%s_p%d_fsysm' % (short, p)))
    emit, n = emitter([td])
    for f in look:
        P = D.panel(C['rgb'](f)); emit([D.frame_img([(t, P) for t in tit], 'look (frame %d)' % f, note='slowed 4x' if C['rep'](f) > 1 else '')], C['rep'](f))
    for f in range(look[-1] + 1, tr):
        cols = [('real (ground truth, not seen)', D.panel(C['rgb'](f)))] + [(tit[j + 1].replace('\n', ' (belief)\n', 1), D.panel(Image.open(tpic(r, p, s, sc, f)))) for j, (r, s) in enumerate(src)]
        emit([D.frame_img(cols, 'camera away (frame %d): four futures of ours (SYS-M), drawn by the scene-memory renderer' % f,
                          note='slowed 4x' if C['rep'](f) > 1 else '')], C['rep'](f))
    ids = sorted(ya)
    tm = ','.join(str(k) for k in ids if ya[k]) or 'none'
    mk = [strip([('true moved: %s' % tm, None)])]
    for j in range(4):
        mv = ','.join(str(k) for k in ids if st['futures'][j][k]) or 'none'
        mk.append(strip([('moved: %s' % mv, None), ('= true joint outcome: %s' % ('YES' if eq[j] else 'no'), (0, 130, 0) if eq[j] else (170, 0, 0))]))
    emit([D.frame_img([('real (return frame)', D.panel(C['rgb'](tr)))] + [(tit[j + 1], D.panel(Image.open(tpic(r, p, s, sc, tr)))) for j, (r, s) in enumerate(src)],
                      'camera returns (frame %d)' % tr, mk=mk, note='mass = group mass / sum over the four (npz mass_norm)')], 60)
    T2.encode(td, mp4)
    json.dump(dict(scene=sc, point=p, sampler='SYS-M (decision C29; S6 of PR8; code/sys_belief_m.py)', npz='sys/belief3/SYSM/p%d/%s_K4.npz' % (p, st['item']),
                   member_ids=st['member_index'], mass_norm=st['mass_norm'], group_mass=st['group_mass'], fill_rule_used=st['fill'],
                   moved_object_ids=[[o for o in st['objects'] if st['futures'][f][o]] for f in range(4)],
                   equals_true_joint_outcome=eq, any_future_equals_truth=any(eq), truth_scored_set_a6=ya,
                   pictures=[str(tpic(r, p, s, sc, tr).parent) for r, s in src], slow_rule='v2b', slow_factor=4, slowed_frames=C['contact'],
                   video_frames=n[0], fps=30, mp4_bytes=mp4.stat().st_size), open(js, 'w'), indent=1, default=int)
    print(mp4, n[0], 'frames', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    sc = full(a[1])
    if a[0] in ('video', 'futures'):          # DK2 addendum 3 (12:20 ET): videos are assembled by dk3_demo.py (plain English, phone size)
        import dk3_demo
        {'video': dk3_demo.cmd_video, 'futures': dk3_demo.cmd_futures}[a[0]](sc, a[2])
    else:
        {'traj': cmd_traj, 'video': cmd_video, 'futures': cmd_futures}[a[0]](sc, a[2])
