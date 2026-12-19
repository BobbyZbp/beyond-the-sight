"""Freeze the EGB coefficients fitted on ALL 126 dev recordings (FINAL PROMPT Dec 15: 'Freeze the EGB coefficients fitted on
all 126'), for the one-shot TEST script. TRAIN data only; reads the features files written by egb.py.

    python egb_freeze.py      -> T2/egb/frozen_coefs.json (+ sha256 printed; the TEST script checks it)

Same model as the cross-fit: per teacher, point, target (moved, fell) and split (survivor, mover):
p = sigmoid(w0 + w1 logit(q) + w2 log d + w3 log(1 + f)), L2 1e-3, q clipped to [1e-3, 1 - 1e-3]; Platt: [1, logit q], all pins.
"""
import hashlib, json, sys
import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import egb  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
out = dict(what='EGB coefficients fitted on all 126 dev recordings (no cross-fit), frozen for the TEST run',
           model='sigmoid(w . [1, logit q, log d, log(1+f)]); platt: [1, logit q]', l2=egb.L2, coefs={}, sources={}, set_hash={})
for teacher in ('A0', 'STEPB2M'):
    for p in (0, 2, 8):
        f = '%s/T2/egb/features_%s_p%d.json' % (OO, teacher, p)
        F = json.load(open(f)); rows = F['rows']
        out['sources']['%s|p%d' % (teacher, p)] = dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), n_pins=len(rows))
        out['set_hash']['%s|p%d' % (teacher, p)] = F['set_hash']
        assert len({r['scene'] for r in rows}) == 126, 'not the 126'
        for tgt, qk, yk in (('moved', 'q', 'y'), ('fell', 'qf', 'yf')):
            for s in ('survivor', 'mover'):
                tr = [r for r in rows if r['s'] == s]
                if not tr:
                    continue
                w = egb.fit_logit(egb.design(tr, qk), np.array([r[yk] for r in tr], float))
                out['coefs']['%s|p%d|%s|%s' % (teacher, p, tgt, s)] = dict(w=w.tolist(), n_train=len(tr), pos_train=int(sum(r[yk] for r in tr)))
            w = egb.fit_logit(egb.design(rows, qk)[:, :2], np.array([r[yk] for r in rows], float))
            out['coefs']['%s|p%d|platt|%s' % (teacher, p, tgt)] = dict(w=w.tolist(), n_train=len(rows))
fn = OO + '/T2/egb/frozen_coefs.json'
json.dump(out, open(fn, 'w'), indent=1)
print(fn, hashlib.sha256(open(fn, 'rb').read()).hexdigest())
for k, v in out['coefs'].items():
    print(k, np.round(v['w'], 3).tolist(), v['n_train'])
