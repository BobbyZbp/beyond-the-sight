"""G0d: sample files complete: 126 items x 3 points, N 1000, weights sum to 1, shapes match the seen file.
Usage: python g0d.py [--quick]. Writes tables/g0d.csv and logs/g0d.json. Exit 0 always; verdict per row in the table."""
import json, os, sys, hashlib
import numpy as np

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
ORA = '/pscratch/sd/b/bobby/rfr_b/deps/gs_physics_filter/oracle_corrected_126_N500/oracle_p%d'
QUICK = '--quick' in sys.argv
LOOK = {0: 3, 2: 5, 8: 11}


def curve_items():
    d = json.load(open(RC + '/curve_set_candidate.json'))
    return sorted(d['sequences'])


def item_name(scene, pt):
    return scene.replace('/', '__') + '__L%d' % LOOK[pt]


def seen_dirs(pt):
    return [RC + '/run_p%d_piece%02d/seen' % (pt, i) for i in range(16)]


def row_files(row, pt):
    """map item -> forecast npz path for a row at a point"""
    out = {}
    if row in ('A0', 'B2'):
        for i in range(16):
            d = RC + '/run_p%d_piece%02d/forecasts/%s' % (pt, i, row)
            if os.path.isdir(d):
                for f in os.listdir(d):
                    if f.endswith('.npz'):
                        out[f[:-4]] = os.path.join(d, f)
    elif row == 'STEPB2M':
        d = RC + '/run_p%d_modelb/forecasts/STEPB2M' % pt
        for f in os.listdir(d):
            if f.endswith('.npz'):
                out[f[:-4]] = os.path.join(d, f)
    elif row == 'ORACLE':
        d = ORA % pt
        for f in os.listdir(d):
            if f.endswith('.npz'):
                out[f[:-4]] = os.path.join(d, f)
    return out


def seen_map(pt):
    out = {}
    for d in seen_dirs(pt):
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith('.npz'):
                    out[f[:-4]] = os.path.join(d, f)
    return out


def main():
    scenes = curve_items()
    h = hashlib.sha256('\n'.join(scenes).encode()).hexdigest()[:16]
    print('curve set', len(scenes), 'hash', h)
    res = {'n_set': len(scenes), 'set_hash': h, 'rows': {}}
    lines = ['row,point,items_expected,items_found,missing,extra,N_values,K_mismatch,weight_sum_bad,nonfinite,pass,folder']
    for row in ('A0', 'B2', 'STEPB2M', 'ORACLE'):
        for pt in (0, 2, 8):
            want = {item_name(s, pt) for s in scenes}
            files = row_files(row, pt)
            seen = seen_map(pt)
            got = set(files) & want
            missing = sorted(want - set(files))
            extra = sorted(set(files) - want)
            Ns, kbad, wbad, nf = set(), [], [], []
            todo = sorted(got)[:4] if QUICK else sorted(got)
            for it in todo:
                f = np.load(files[it], allow_pickle=False)
                pos, q, w = f['position'], f['quaternion'], f['weight']
                Ns.add(int(w.shape[0]))
                if it in seen:
                    K = np.load(seen[it], allow_pickle=False)['object_ids'].shape[0]
                    if pos.shape[1] != K or q.shape[1] != K:
                        kbad.append(it)
                if abs(float(w.sum()) - 1) > 1e-6 or (w < 0).any():
                    wbad.append(it)
                if not (np.isfinite(pos).all() and np.isfinite(q).all() and np.isfinite(w).all()):
                    nf.append(it)
            ok = (not missing) and Ns == {1000} and not kbad and not wbad and not nf
            folder = os.path.dirname(next(iter(files.values()))) if files else ''
            res['rows']['%s_p%d' % (row, pt)] = dict(found=len(got), missing=missing, extra=extra, N=sorted(Ns),
                                                     K_mismatch=kbad, weight_bad=wbad, nonfinite=nf, ok=ok)
            lines.append('%s,%d,%d,%d,%d,%d,%s,%d,%d,%d,%s,%s' % (row, pt, len(want), len(got), len(missing), len(extra),
                         '|'.join(map(str, sorted(Ns))), len(kbad), len(wbad), len(nf), ok, folder))
            print(lines[-1])
    if not QUICK:
        open(OO + '/tables/g0d.csv', 'w').write('\n'.join(lines) + '\n')
        json.dump(res, open(OO + '/logs/g0d.json', 'w'), indent=1)


main()
