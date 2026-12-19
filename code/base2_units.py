"""Card D (builder, baseline rows; decision.md C5): stage the base2 GPU units for sys_probe_curve.py. Login node, CPU only.
    python base2_units.py --root jobs/run_base2 [--check]
Queues (claimed in file-name order; the node script reads prompt before probe):
  ROOT/queue/prompt/todo : PROMPT rows P1, P2, P3; base VACE-1.3B; seed 0; all 126 dev recordings; points +0 and +2   (756 units)
  ROOT/queue/probe/todo  : PROBE rows FREEZE ('static'), REVERSE ('reverse'), NOBALL ('noball'); seed 0; 64 recordings;
                           points +0 and +8 (384 units). NOBALL sorts last (prefix 29) so it can be held back on its own.
Dev list = sorted scenes of T3/readout_real.json "frames". Probe recordings: deps/.../curve_set_128_half_a.json if every one of
its recordings is a dev recording and it has >= 64 of them (first 64 sorted), else the first 64 of the sorted dev list; the list
and the reason are written to sys/probe_recordings.json. Existing unit files (todo, claimed, done) are never overwritten.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys_probe_curve as E  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
HALF_A = '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0/v3/curve_set_128_half_a.json'
PROMPTS = {   # decision.md C5, copied exactly
    'P1': "A static camera view of a wooden table. A white ball rolls fast into colourful bowling pins and knocks them over; the pins fall and scatter.",
    'P2': "A static camera view of a wooden table with colourful bowling pins. A white ball strikes the pins with a hard collision; several pins topple, roll and come to rest lying on the table.",
    'P3': "A static camera view of a wooden table. A bowling strike in real time: the white ball hits the pins, the pins are knocked down and tumble across the table.",
}
PROBES = (('21', 'FREEZE', 'static'), ('22', 'REVERSE', 'reverse'), ('29', 'NOBALL', 'noball'))


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def probe_recordings(dev):
    h = json.load(open(HALF_A))['sequences']
    hs = sorted(h)
    missing = [s for s in hs if s not in set(dev)]
    if not missing and len(hs) >= 64:
        return hs[:64], dict(source=HALF_A, rule='all of half_a are dev and >= 64: first 64 sorted')
    return dev[:64], dict(source='first 64 of the sorted dev list (T3/readout_real.json frames)',
                          rule='decision.md C5 / card D: half_a used only if every recording in it is dev and it has >= 64',
                          half_a=HALF_A, half_a_n=len(hs), half_a_not_in_dev=missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=OO + '/jobs/run_base2'); ap.add_argument('--check', action='store_true')
    ap.add_argument('--probe-list', default=OO + '/sys/probe_recordings.json')
    a = ap.parse_args()
    dev = dev_list()
    assert len(dev) == 126, len(dev)
    items = {p: E.seen_items(p) for p in (0, 2, 8)}
    for p in items:
        assert set(dev) <= set(items[p]), 'dev recording without a seen file at +%d' % p
    probe, why = probe_recordings(dev)
    units = {'prompt': {}, 'probe': {}}
    for i, (P, text) in enumerate(sorted(PROMPTS.items())):
        for p in (0, 2):
            for s in dev:
                units['prompt']['1%d_%s_p%d_s0_%s.json' % (i + 1, P.lower(), p, s.split('/')[-1])] = dict(
                    E.clip_spec(p, s), seed=0, model='1.3B', prompt=text, row='B2_%s' % P)
    for pre, row, ed in PROBES:
        for p in (0, 8):
            for s in probe:
                units['probe']['%s_%s_p%d_s0_%s.json' % (pre, row.lower(), p, s.split('/')[-1])] = dict(
                    E.clip_spec(p, s), seed=0, model='1.3B', edit=ed, row='B2_%s' % row)
    print('units prompt', len(units['prompt']), 'probe', len(units['probe']), '| probe recordings', len(probe), why['source'])
    assert len(units['prompt']) == 756 and len(units['probe']) == 384
    if a.check:
        return
    pl = Path(a.probe_list); pl.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(why, n=len(probe), recordings=probe, points=[0, 8], seed=0, written_by='code/base2_units.py (card D)')
    if pl.exists():
        assert json.load(open(pl))['recordings'] == probe, 'probe list changed'
    else:
        pl.write_text(json.dumps(rec, indent=1))
    for qn, us in units.items():
        q = Path(a.root) / 'queue' / qn
        (q / 'todo').mkdir(parents=True, exist_ok=True)
        n = 0
        for k, u in sorted(us.items()):
            if (q / 'todo' / k).exists() or (q / 'done' / k).exists() or ((q / 'claimed').exists() and list((q / 'claimed').glob('*/' + k))):
                continue
            tmp = q / 'todo' / (k + '.tmp'); tmp.write_text(json.dumps(u)); os.rename(tmp, q / 'todo' / k); n += 1
        print('staged', n, 'new units in', q / 'todo')


if __name__ == '__main__':
    main()
