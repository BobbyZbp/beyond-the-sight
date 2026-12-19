"""Card S2 step 1 (role scorer): re-read the existing video rows with read-out v2, exactly as their v1 readers do; only the read
function changes. CPU only. New files only (refuses to overwrite).

Rows and their v1 readers (reproduced here line for line, read function as a parameter):
  BASE   : T3/video_s012_p{k}.json   <- e3_curve.py read --out jobs/run_video/clips --seeds 0,1,2   (same as base2_read.py --row BASE)
  LORA   : T3/lora_full_f{K}_p{k}.json <- e3_curve.py read --out jobs/run_lora/fK/clips_LORA_fK --seeds 0,1,2
  FROZEN : T3/base2_FROZEN_p{k}.json <- base2_read.py --row FROZEN (sys/frozen_video, one sample per recording, no seed level)
Reader logic (identical for all): scenes = sorted(readout_real.json "frames"); pins = sorted readout_real.json "pins"[scene];
reference A = sm.Cam(g.Seq(s), camera, t_turn); per finished sample, F = readout_frame.png[..., :3]; read(F, A, pins);
moved = not stayed; p = mean over the samples that returned the pin; K_per_pin = their number.
Output: the v1 file's format and key order (non-read fields such as "clips", "seeds", "row", "recordings" as the v1 reader
writes them) plus "per_sample" ({"scene|object": [0/1 per sample, seed order]}) and "readout" ("v1" or "v2").
    python reread2.py --row BASE|LORA|FROZEN --point K [--fold F] --readout v1|v2 --outdir DIR
    python reread2.py --row G2 --readout v1|v2 --outdir DIR   (G2 renders: DIR/g2_renderer.csv + g2_summary.json, as g2_render_gt.py score)
    python reread2.py --golden FILE_NEW FILE_V1     (bit-for-bit check: FILE_NEW minus per_sample/readout == FILE_V1)
Default outdir: T3r2 for v2. Run with a clean environment (no RFR_* variables), as the v1 readers.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
E3R = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout'
SRC = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src'
EXTRA = ('per_sample', 'readout')


def v1_name(row, point, fold):
    return {'BASE': 'video_s012_p%d.json' % point, 'LORA': 'lora_full_f%d_p%d.json' % (fold, point),
            'FROZEN': 'base2_FROZEN_p%d.json' % point}[row]


def get_read(version):
    sys.path.insert(0, E3R); sys.path.insert(1, SRC)
    if version == 'v1':
        from readout_rule import read
    else:
        sys.path.insert(0, OO + '/code')
        from readout2 import read
    return read


def reread(row, point, fold, version):
    read = get_read(version)
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    v1 = json.load(open(OO + '/T3/' + v1_name(row, point, fold)))
    if row == 'BASE':
        base = Path(OO + '/jobs/run_video/clips') / ('p%d' % point); seeds = '0,1,2'
    elif row == 'LORA':
        base = Path(OO + '/jobs/run_lora/f%d/clips_LORA_f%d' % (fold, fold)) / ('p%d' % point); seeds = '0,1,2'
    else:
        base = Path(OO + '/sys/frozen_video') / ('p%d' % point); seeds = ''
    p, per, ps, n_rec = {}, {}, {}, 0
    for s in sorted(rr['frames']):
        fr = rr['frames'][s]
        pins = sorted(int(k) for k in rr['pins'][s]) if s in rr['pins'] else []
        d = base / s.replace('/', '__')
        if row == 'FROZEN':
            fins = [d / 'FINISHED'] if (d / 'FINISHED').exists() else []
        else:
            fins = sorted(d.glob('seed*/FINISHED'))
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
                key = '%s|%d' % (s, k)
                p[key] = float(np.mean(v)); per[key] = len(v); ps[key] = [int(x) for x in v]
    if row == 'FROZEN':   # base2_read.py field order
        out = dict(point=point, row='FROZEN', seeds=v1['seeds'], K_per_pin=per, p=p, clips=v1['clips'], recordings=n_rec)
    else:                 # e3_curve.py cmd_read field order
        out = dict(point=point, seeds=v1['seeds'], K_per_pin=per, p=p, clips=v1['clips'])
    assert list(out) == list(v1), (list(out), list(v1))
    out['per_sample'] = ps; out['readout'] = version
    return out


def reread_g2(version, outdir):
    """G2 row (scene-memory renders of ground-truth states, 10 recordings) exactly as g2_render_gt.py cmd_score; only the read
    function changes. real_call: v1 from T3/readout_real.json (as cmd_score), v2 from T3/readout2_real.json (checked here
    against v2 on the real frame). Writes <outdir>/g2_renderer.csv (format of tables/g2_renderer.csv) and g2_summary.json
    (format of g2/g2_summary.json, verdict left empty: S2 writes no verdict)."""
    import csv
    sys.path.insert(0, OO + '/code')
    from g2_render_gt import sample, short, labels, G2
    read = get_read(version)
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    rj = rr if version == 'v1' else json.load(open(OO + '/T3/readout2_real.json'))
    pins = json.load(open(OO + '/T2/scores/pins_p8.json'))['pins']
    truth = {(p['scene'], int(p['object'])): float(p['outcome']) for p in pins if p['method'] == 'FROZEN'}
    rows, checks, skipped = [], [], {}
    for sc in sample():
        f = Path(G2) / short(sc) / 'render_return.png'
        if not f.exists():
            skipped[sc] = 'not rendered'; continue
        fr = rr['frames'][sc]; ids = sorted(int(k) for k in rr['pins'][sc])
        seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn']); Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
        Fr = np.array(Image.open(f))[..., :3]
        out_r, _ = read(Fr, A, ids); out_real, _ = read(Rf.rgb, A, ids)
        frames, oids, P, Q, V = labels(sc); i0, i1 = frames.index(fr['t_turn']), frames.index(fr['t_return'])
        for k in ids:
            real_json = rj['pins'][sc][str(k)]
            if k in out_real:
                checks.append(dict(json_moved=bool(real_json['moved']), here_moved=not out_real[k]['stayed'],
                                   json_frac=real_json.get('frac'), here_frac=out_real[k]['frac']))
            vk = bool(V[i0, oids.index(k)] and V[i1, oids.index(k)]) if k in oids else False
            rows.append(dict(scene=sc, object=k, truth=truth.get((sc, k)), real_call=int(bool(real_json['moved'])),
                             render_call=(int(not out_r[k]['stayed']) if k in out_r else None),
                             render_frac=(round(out_r[k]['frac'], 4) if k in out_r else None), label_valid=int(vk)))
    Path(outdir).mkdir(parents=True, exist_ok=True)
    with open(Path(outdir) / 'g2_renderer.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['scene', 'object', 'truth', 'real_call', 'render_call', 'render_frac', 'label_valid'])
        w.writeheader(); [w.writerow(r) for r in rows]
    same = [r for r in rows if r['truth'] is not None and r['render_call'] is not None and r['label_valid']]
    a_real = float(np.mean([r['real_call'] == r['truth'] for r in same])); a_rend = float(np.mean([r['render_call'] == r['truth'] for r in same]))
    cm = lambda c: dict(tp=sum(r[c] == 1 and r['truth'] == 1 for r in same), fp=sum(r[c] == 1 and r['truth'] == 0 for r in same),
                        fn=sum(r[c] == 0 and r['truth'] == 1 for r in same), tn=sum(r[c] == 0 and r['truth'] == 0 for r in same))
    rep = dict(readout=version, scenes_rendered=len({r['scene'] for r in rows}), objects_compared=len(same), agree_truth_real=a_real,
               agree_truth_render=a_rend, diff=a_rend - a_real, verdict=None,
               render_vs_real_call_agreement=float(np.mean([r['render_call'] == r['real_call'] for r in same])),
               truth_moved=sum(r['truth'] == 1 for r in same), confusion_render=cm('render_call'), confusion_real=cm('real_call'),
               readout_real_reproduced=dict(n=len(checks), moved_equal=sum(c['json_moved'] == c['here_moved'] for c in checks),
                                            max_frac_diff=max(abs(c['json_frac'] - c['here_frac']) for c in checks)), skipped=skipped)
    with open(Path(outdir) / 'g2_summary.json', 'x') as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep))


def golden(new, old):
    a = json.load(open(new)); b_bytes = open(old).read(); b = json.loads(b_bytes)
    for k in EXTRA:
        a.pop(k, None)
    same_obj = a == b
    same_bytes = json.dumps(a) == b_bytes
    keys = set(a['p']) | set(b['p'])
    diff = [k for k in keys if a['p'].get(k) != b['p'].get(k) or a['K_per_pin'].get(k) != b['K_per_pin'].get(k)]
    print('GOLDEN %s vs %s: pins %d/%d, differing pins %d, objects equal %s, bytes equal %s -> %s' % (
        new, old, len(a['p']), len(b['p']), len(diff), same_obj, same_bytes, 'PASS' if same_obj and same_bytes else 'FAIL'))
    return 0 if (same_obj and same_bytes) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', choices=('BASE', 'LORA', 'FROZEN', 'G2')); ap.add_argument('--point', type=int, choices=(0, 2, 8))
    ap.add_argument('--fold', type=int, default=-1); ap.add_argument('--readout', choices=('v1', 'v2'))
    ap.add_argument('--outdir', default=OO + '/T3r2'); ap.add_argument('--golden', nargs=2)
    a = ap.parse_args()
    if a.golden:
        sys.exit(golden(*a.golden))
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    if a.row == 'G2':
        return reread_g2(a.readout, a.outdir)
    assert (a.row == 'LORA') == (a.fold >= 0)
    dest = Path(a.outdir) / v1_name(a.row, a.point, a.fold)
    if dest.exists():
        sys.exit('refusing to overwrite %s' % dest)
    out = reread(a.row, a.point, a.fold, a.readout)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, 'x') as f:
        json.dump(out, f)
    n_moved = sum(sum(v) for v in out['per_sample'].values()); n = sum(len(v) for v in out['per_sample'].values())
    print('reread', a.readout, a.row, 'f%d' % a.fold if a.fold >= 0 else '', 'p%d' % a.point, 'pins', len(out['p']),
          'samples read moved %d of %d' % (n_moved, n), '->', dest)


if __name__ == '__main__':
    main()
