"""Second half of G0c: the same E3 read-out rule (unchanged) applied to the real camera-A t_return frames AFTER one VACE VAE
encode/decode (written by e3_curve.py vae: <frames dir>/<scene with __>.png, 640x480 centre crop). Reference = camera A's
t_turn frame and masks, the same frames and pins as readout_real.py (T3/readout_real.json). Truth = the curve's outcome.

    PYTHONPATH=/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src python readout_vae.py --frames DIR [--quick]
Writes oov2/T3/readout_vae.json and tables/g0c_vae.csv (not with --quick).
"""
import json, sys
import numpy as np
from PIL import Image

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
from readout_rule import read  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def main():
    quick = '--quick' in sys.argv
    fd = sys.argv[sys.argv.index('--frames') + 1]
    rr = json.load(open(OO + '/T3/readout_real.json'))
    scenes = sorted(rr['frames'])
    assert len(scenes) == 126 and all('/train/' in s for s in scenes)
    if quick:
        scenes = scenes[:3]
    res, missing = {}, []
    for s in scenes:
        f = rr['frames'][s]
        pins = sorted(int(k) for k in rr['pins'].get(s, {}))
        try:
            F = np.array(Image.open('%s/%s.png' % (fd, s.replace('/', '__'))).convert('RGB'))
        except FileNotFoundError:
            missing.append(s); continue
        if F.shape[:2] != (480, 640):
            F = np.array(Image.fromarray(F).resize((640, 480)))
        seq = g.Seq(s)
        A = sm.Cam(seq, f['camera'], f['t_turn'])
        out, _ = read(F, A, pins)
        res[s] = {str(k): dict(moved=not v['stayed'], frac=v['frac'], truth=rr['pins'][s][str(k)]['truth'],
                               real_read=rr['pins'][s][str(k)]['moved']) for k, v in out.items()}
        print(s[-5:], 'readable', len(out), 'of', len(pins), flush=True)
    pins = [v for d in res.values() for v in d.values()]
    n = len(pins)
    acc = sum((p['moved'] == bool(p['truth'])) for p in pins) / max(n, 1)
    agree = sum(p['moved'] == p['real_read'] for p in pins) / max(n, 1)
    tp = sum(p['moved'] and p['truth'] for p in pins); fn = sum((not p['moved']) and p['truth'] for p in pins)
    summ = dict(recordings=len(res), missing_frames=len(missing), readable_pins=n, accuracy=acc, agreement_with_real_readout=agree,
                recall_moved=tp / max(tp + fn, 1), pass_080=acc >= 0.80, real_half_accuracy=rr['summary']['accuracy'],
                g0c_pass=bool(acc >= 0.80 and rr['summary']['accuracy'] >= 0.80 and not missing))
    print(json.dumps(summ))
    if not quick:
        json.dump(dict(summary=summ, frames_dir=fd, missing=missing, pins=res), open(OO + '/T3/readout_vae.json', 'w'), indent=0)
        with open(OO + '/tables/g0c_vae.csv', 'w') as fo:
            fo.write('quantity,value,source\n')
            for k, v in summ.items():
                fo.write('%s,%s,oov2/T3/readout_vae.json (code/readout_vae.py)\n' % (k, v))


main()
