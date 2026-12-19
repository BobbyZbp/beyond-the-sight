"""VACE-14B +0 over-calling audit (rule: report/audit_w14b_rule.md, written before this script ran). Adapted from audit_f1p8.py.
    python audit_w14b.py calls      -> audit/w14b_p0/calls.json   (per (stayed pin, seed) read-out call on each clip's readout frame)
    python audit_w14b.py panels     -> audit/w14b_p0/panels/audit_###.png + audit/w14b_p0/KEY_sealed.json (group per panel; not printed)
    python audit_w14b.py score LABELS.csv -> tables/audit_w14b.csv + printed shares (Wilson 95 %)
"""
import json, os, sys, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(0, B + '/deps/code/released-from-rest/src')
CL = Path(OO + '/jobs/run_b14/clips14b/p0')
AD = Path(OO + '/audit/w14b_p0'); AD.mkdir(parents=True, exist_ok=True)


def survivors():
    pins = json.load(open(OO + '/T2/scores/pins_p0.json'))['pins']        # pins that really STAYED (outcome 0) at +0
    return {(o['scene'], int(o['object'])) for o in pins if o['method'] == 'FROZEN' and o['outcome'] == 0}


def cmd_calls():
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    surv = survivors()
    out = []
    for s, fr in sorted(rr['frames'].items()):
        pins = sorted(int(k) for k in rr['pins'].get(s, {}) if (s, int(k)) in surv)
        if not pins:
            continue
        A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
        for sd in range(2):
            d = CL / s.replace('/', '__') / ('seed%d' % sd)
            if not (d / 'FINISHED').exists():
                continue
            F = np.array(Image.open(d / 'readout_frame.png'))[..., :3]
            res, _ = read(F, A, pins)
            for k, v in res.items():
                out.append(dict(scene=s, pin=k, seed=sd, moved=not v['stayed'], frac=v['frac']))
    json.dump(out, open(AD / 'calls.json', 'w'))
    # gate: equal to the per-pin p of T3/video14b_p0.json (seeds 0-1)
    V = json.load(open(OO + '/T3/video14b_p0.json'))['p']
    agg = {}
    for o in out:
        agg.setdefault('%s|%d' % (o['scene'], o['pin']), []).append(o['moved'])
    diff = [abs(np.mean(v) - V[k]) for k, v in agg.items() if k in V]
    print('units', len(out), 'moved', sum(o['moved'] for o in out), 'pins', len(agg), 'max |p - J p|', max(diff) if diff else None)


def sample():
    calls = json.load(open(AD / 'calls.json'))
    rng = np.random.default_rng(0)
    picked = {}
    for grp, flag in (('M', True), ('N', False)):
        units = [c for c in calls if c['moved'] == flag and c['scene'] != 'bowling/train/scene_00019']   # seen before the rule
        order = rng.permutation(len(units))
        seen_pin, per_rec, sel = set(), {}, []
        for i in order:
            c = units[i]
            if (c['scene'], c['pin']) in seen_pin or per_rec.get(c['scene'], 0) >= 2:
                continue
            sel.append(c); seen_pin.add((c['scene'], c['pin'])); per_rec[c['scene']] = per_rec.get(c['scene'], 0) + 1
            if len(sel) == 40:
                break
        picked[grp] = sel
    return picked


def crop_box(mask, H, W, m=40):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = max(ys.min() - m, 0), min(ys.max() + m, H), max(xs.min() - m, 0), min(xs.max() + m, W)
    return y0, y1, x0, x1


def cmd_panels():
    import imageio.v2 as imageio
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    picked = sample()
    allu = [('M', c) for c in picked['M']] + [('N', c) for c in picked['N']]
    random.Random(1).shuffle(allu)
    PD = AD / 'panels'; PD.mkdir(exist_ok=True)
    key = []
    for i, (grp, c) in enumerate(allu):
        s, k, sd = c['scene'], c['pin'], c['seed']
        fr = rr['frames'][s]
        A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
        mask = A.ids == k
        y0, y1, x0, x1 = crop_box(mask, *mask.shape)
        d = CL / s.replace('/', '__') / ('seed%d' % sd)
        meta = json.load(open(d / 'meta.json'))
        rd = imageio.get_reader(str(d / 'clip.mp4')); frames = [f for f in rd]; rd.close()
        nctx = len(meta['real_frames_used']); ri = meta['readout_model_frame']
        mids = sorted(set(int(round(x)) for x in np.linspace(nctx - 1, ri, 6)[1:-1]))
        X0 = (meta['width'] - 640) // 2
        tiles = []
        a = Image.fromarray(A.rgb[y0:y1, x0:x1].copy()); dr = ImageDraw.Draw(a)
        ys, xs = np.nonzero(mask[y0:y1, x0:x1] & ~np.roll(mask[y0:y1, x0:x1], 1, 0))
        for yy, xx in zip(ys, xs):
            dr.point((xx, yy), fill=(255, 255, 0))
        tiles.append(('t_turn real', a))
        for j in mids + [ri]:
            f = frames[j][:, X0:X0 + 640]
            tiles.append(('clip f%d' % j + (' (read-out)' if j == ri else ''), Image.fromarray(f[y0:y1, x0:x1])))
        sc = 200 / max(y1 - y0, 1)
        tw = [int(t.width * sc) for _, t in tiles]
        # amendment A1: two full-frame tiles (t_turn real with the crop box and mask outline; read-out frame with the crop box)
        fa = Image.fromarray(A.rgb.copy()); df = ImageDraw.Draw(fa)
        my_, mx_ = np.nonzero(mask); [df.point((xx, yy), fill=(255, 255, 0)) for yy, xx in zip(my_, mx_)]
        df.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=2)
        fr_ = Image.fromarray(frames[ri][:, X0:X0 + 640].copy()); ImageDraw.Draw(fr_).rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=2)
        full = [('FULL t_turn real', fa.resize((266, 200))), ('FULL clip read-out', fr_.resize((266, 200)))]
        P = Image.new('RGB', (sum(tw) + 8 * len(tiles) + 2 * 274, 230), 'white'); dp = ImageDraw.Draw(P); xo = 0
        for (lab, t), w in zip(tiles, tw):
            P.paste(t.resize((w, 200)), (xo, 25)); dp.text((xo + 2, 5), lab, fill='black'); xo += w + 8
        for lab, t in full:
            P.paste(t, (xo, 25)); dp.text((xo + 2, 5), lab, fill='black'); xo += 274
        name = 'audit_%03d.png' % i
        P.save(PD / name)
        key.append(dict(panel=name, group=grp, **c))
    json.dump(key, open(AD / 'KEY_sealed.json', 'w'))
    print('panels', len(key), 'in', PD)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def cmd_score(lab_file):
    key = {k['panel']: k for k in json.load(open(AD / 'KEY_sealed.json'))}
    labs = {}
    for line in open(lab_file):
        if line.startswith('panel'):
            continue
        p, l = line.strip().split(',')[:2]
        labs[p] = l
    rows = ['group,label,count,n,share,wilson_lo,wilson_hi,source']
    for grp in ('M', 'N'):
        ps = [p for p, k in key.items() if k['group'] == grp]
        n = len(ps)
        for lab in ('STILL', 'DISPLACED', 'FELL', 'ARTIFACT', 'SCENE_SHIFT', 'UNCLEAR'):
            c = sum(labs.get(p) == lab for p in ps)
            sh, lo, hi = wilson(c, n)
            rows.append('%s,%s,%d,%d,%.3f,%.3f,%.3f,oov2/audit/w14b_p0 (labels %s; panels audit/w14b_p0/panels)' % (grp, lab, c, n, sh, lo, hi, os.path.basename(lab_file)))
    open(OO + '/tables/audit_w14b.csv', 'w').write('\n'.join(rows) + '\n')
    with open(OO + '/tables/audit_w14b_units.csv', 'w') as f:
        f.write('panel,group,scene,pin,seed,readout_frac,label\n')
        for p, k in sorted(key.items()):
            f.write('%s,%s,%s,%d,%d,%.3f,%s\n' % (p, k['group'], k['scene'], k['pin'], k['seed'], k['frac'], labs.get(p, '')))
    print('\n'.join(rows))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'calls':
        cmd_calls()
    elif c == 'panels':
        cmd_panels()
    elif c == 'score':
        cmd_score(sys.argv[2])
