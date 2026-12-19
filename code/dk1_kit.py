"""DK1 (cards/DK1_renderer_demo_kit_v1.md) step 3-4: assemble demo kit v1. ONE process, CPU, no drawing.
Scenes by decision C21 only: indices 0, 5, ..., 115 of the sorted development list (T3/readout_real.json), points +0 and +2.
Every number written here comes from the npz files (sys/belief3/SYSM, SYS, sys/naive), from the json side files of the videos
(made by code/dk1_demo.py from the same npz files), or from report/common/numbers.tex (CLAIMS_AND_LIMITS.md, copied text).

    python dk1_kit.py truth     golden checks of the equals-truth computation (126 recordings) + failure list -> demo/dk1/futures_all.json
    python dk1_kit.py old       copies of the old same-vector futures files -> demo/tier0_v2/old_same_vector/ (originals untouched)
    python dk1_kit.py kit       copy the videos into SHARE/export/final/demo_kit/, write captions.json, FAILURE_CASES.md/.json,
                                CLAIMS_AND_LIMITS.md, FILES.txt (new files only; refuses to overwrite a different file)
    python dk1_kit.py check     (env/video python) H.264 / yuv420p / size < 50 MB / frame count / duration of every kit mp4 against
                                captions.json; file list of the kit against captions.json; total size -> demo_kit/CHECKS.txt
"""
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
SHARE = '/global/cfs/cdirs/m4999/rfr_oov2_handoff'
KIT = Path(SHARE) / 'export/final/demo_kit'
VD = Path(OO) / 'demo/dk1/videos'
FA = Path(OO) / 'demo/dk1/futures_all.json'
FPS = 30
COLS = ['real', 'frozen memory', 'base video model', 'naive physics', 'ours']
SHORT = ['real', 'frozen', 'basevideo', 'naive', 'ours']


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def c21():
    d = dev_list()
    return [(i, d[i]) for i in range(0, 120, 5)]


def cmd_truth():
    import numpy as np
    sys.path.insert(0, OO + '/code'); sys.path.insert(0, B + '/deps/code/rfr-v2-stage0')
    import egb as E
    import sys_belief2 as S2
    out = {}
    for k in (0, 2):
        its = E.items_for(k); rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))['rows']; vset = S2.video_set(k)
        T2 = {}
        for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']:
            if o['method'] == 'FROZEN':
                T2[(o['scene'], int(o['object']))] = int(o['outcome'])
        cov = 0; recs = {}
        for s in dev_list():
            it = its[s]; z = np.load(OO + '/sys/belief3/SYSM/p%d/%s_K4.npz' % (k, it['item']))
            objs = [int(o) for o in z['objects']]
            rs = {int(r['object']): int(r['y']) for r in rows if r['scene'] == s}
            ya = {o: rs[o] for o in objs if (s, o) in vset}
            eq = [bool(all(int(z['moved'][f, objs.index(o)]) == y for o, y in ya.items())) for f in range(4)]
            cov += any(eq)
            t2 = {o: T2[(s, o)] for o in ya if (s, o) in T2}
            recs[s] = dict(item=it['item'], member_index=[int(m) for m in z['member_index']], mass_norm=[round(float(x), 4) for x in z['mass_norm']],
                           moved_object_ids=[[o for j, o in enumerate(objs) if z['moved'][f, j]] for f in range(4)], equals_truth=eq,
                           any_future_equals_truth=any(eq), truth_scored_set=ya, truth_T2_frozen_same_set=t2,
                           truth_sources_agree=(t2 == ya))
        out[k] = dict(coverage=cov / len(recs), n=len(recs), recordings=recs)
        print('+%d K=4 joint coverage SYS-M %.4f (%d/%d)' % (k, cov / len(recs), cov, len(recs)))
    gold = {0: .333, 2: .532}
    for k in (0, 2):
        assert abs(out[k]['coverage'] - gold[k]) < 5e-4, ('coverage golden check failed', k, out[k]['coverage'])
    fj = json.load(open(OO + '/demo/futures_sysm.json'))
    for e in fj['items']:
        r = out[e['point']]['recordings'][e['scene']]
        assert r['equals_truth'] == [f['equals_truth'] for f in e['futures']], e['scene']
        assert r['member_index'] == [f['member_index'] for f in e['futures']]
    print('golden: coverage .333/.532 and the %d entries of demo/futures_sysm.json reproduced' % len(fj['items']))
    fail = [dict(dev_index=i, recording=s.split('/')[-1], point=k) for i, s in c21() for k in (0, 2)
            if not out[k]['recordings'][s]['any_future_equals_truth']]
    dis = [(s.split('/')[-1], k) for i, s in c21() for k in (0, 2) if not out[k]['recordings'][s]['truth_sources_agree']]
    res = dict(written=time.strftime('%F %T'), source='code/dk1_kit.py truth; sys/belief3/SYSM npz moved; truth = features_A0 y on '
               'sys_belief2.video_set (A6 definition)', golden=dict(coverage_p0=out[0]['coverage'], coverage_p2=out[2]['coverage'],
               futures_sysm_json_entries_reproduced=len(fj['items'])),
               failure_rule='C21 recordings (dev indices 0, 5, ..., 115) x look point (+0, +2) where none of the four SYS-M futures moves '
               'exactly the truly moved scored pins (card DK1 step 3)', failure_cases=fail, truth_source_disagreements_c21=dis,
               points={str(k): out[k] for k in (0, 2)})
    tmp = FA.with_suffix('.tmp'); json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, FA)
    print('failure cases: %d of %d (recording, point); truth source disagreements on C21: %s' % (len(fail), 2 * len(c21()), dis))


def cmd_old():
    src = Path(OO) / 'demo/tier0_v2'; dst = src / 'old_same_vector'; dst.mkdir(exist_ok=True)
    n = 0
    for f in sorted(src.iterdir()):
        if f.is_file() and re.search(r'_p\d_futures(\.mp4|\.png|\.json|_mp4\.json)$', f.name):
            t = dst / f.name
            if not t.exists():
                shutil.copy2(f, t); n += 1
    rd = dst / 'README.md'
    if not rd.exists():
        rd.write_text('# old_same_vector (DK1, %s)\nNOT TO BE SHOWN: these "futures" files show SYS samples 0-3, which share one moved-vector '
                      '(the same set of moved objects) in 126/126 recordings at +2 and 124/126 at +0 (decision C30 (a)); decision C29 (3): '
                      '"several futures" means the four SYS-M futures. The replacements are demo/dk1/videos/<scene>_p<k>_futures_sysm.mp4.\n'
                      'These are copies; the originals in demo/tier0_v2/ were left in place because the DK1 card also says to change no '
                      'existing file (moving them is one `mv` if the commander wants it).\n' % time.strftime('%F %T'))
    print('copied', n)


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        assert sha(dst) == sha(src), ('different file exists', dst)
        return
    tmp = dst.with_name(dst.name + '.tmp'); shutil.copyfile(src, tmp); os.replace(tmp, dst)


# ---------- CLAIMS_AND_LIMITS.md: sentences copied from report/common/body.tex, macros resolved from numbers.tex ----------
PICK = [  # (first words of the copied text, last words) inside body.tex
    ('Data and protocol', r'\nTestRecordings{} TEST recordings are sealed and were not opened.'),
    ('Data and protocol', 'All verdicts are exploratory, and some thresholds were written after earlier development numbers had been seen.'),
    ('The instrument', r'The scene-memory renderer passes its check, read with read-out v1 as its rule was written: on true end states of \nGTwoScenes{} recordings (\nGTwoObjects{} objects) the read-out agrees with the labels on \nGTwoRender{} of objects, against \nGTwoReal{} on the real frames (rule: within \nGTwoRule).'),
    ('Four futures', None),
    ('Video rows', 'No main or gate verdict exists yet.'),
    ('Limits', None),
]


def tex_text():
    nums = {}
    for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', open(OO + '/report/common/numbers.tex').read(), re.M):
        nums[m.group(1)] = m.group(2)
    body = open(OO + '/report/common/body.tex').read().split('\n')

    def conv(t):
        while True:                                            # extended-version-only text: dropped (short version kept)
            m = re.search(r'\\ifext(\{\})?', t)
            if not m:
                break
            e = t.index('\\fi', m.end()) + 3; e += 2 if t[e:e + 2] == '{}' else 0; t = t[:m.start()] + t[e:]
        t = re.sub(r'\\(n[A-Za-z]+)(\{\})?', lambda m: nums[m.group(1)], t)
        t = t.replace('\\m', '-').replace('\\textminus{}', '-').replace('\\textminus', '-')
        t = re.sub(r'Table~\\ref\{tab:(\w+)\}', r'Table "\1" of the report', t)
        t = re.sub(r'Sec\.~\\ref\{sec:(\w+)\}', r'Sec. "\1"', t)
        t = re.sub(r'\s*\\cite\{([^}]*)\}', r' [\1]', t)
        t = re.sub(r'\\label\{[^}]*\}', '', t)
        t = re.sub(r'\\textbf\{([^}]*)\}', r'**\1**', t)
        t = re.sub(r'\\texttt\{([^}]*)\}', r'`\1`', t)
        t = t.replace("$d'$", "d'").replace('$K$', 'K').replace('$^\\circ$', ' deg').replace('\\,\\%', '%').replace('\\,', ' ')
        t = t.replace('``', '"').replace("''", '"').replace('~', ' ').replace('\\_', '_').replace('$', '')
        return re.sub(r'\s+', ' ', t).strip()
    out = []
    for head, sent in PICK:
        ln = [i for i, l in enumerate(body) if l.startswith('\\textbf{' + head)]
        assert len(ln) == 1, head
        line = body[ln[0]]
        if sent is None:
            out.append((ln[0] + 1, conv(line)))
        else:
            assert sent in line, (head, sent[:40])
            out.append((ln[0] + 1, conv(sent)))
    leftover = [t for _, t in out if '\\' in t]
    assert not leftover, leftover
    return out


def claims_md():
    parts = ['# CLAIMS AND LIMITS (demo kit v1)', '',
             'Two statements required by the DK1 task card (descriptions of the videos, not results):', '',
             '- The "ours" column is the Tier 0 scene-memory render of a sampled physics state (row SYS_A0 = sys/belief3/SYS, sample 0; '
             'the four futures are the row SYS-M), not a video model.',
             '- The "base video model" column is one seed (seed 0) of base Wan2.1-VACE-1.3B, no LoRA.', '',
             'Everything below is copied from report/common/body.tex (Sec. 4 "Experiments", including its Limits paragraph; source line given), with '
             'the number macros replaced by their values in report/common/numbers.tex and LaTeX markup removed. Text of the extended version '
             '(\\ifext) is left out. No claim was added.', '']
    for ln, t in tex_text():
        parts += ['> %s' % t, '', '(report/common/body.tex line %d)' % ln, '']
    return '\n'.join(parts)


def ff_frames(f):
    import imageio_ffmpeg as iff
    g = iff.read_frames(str(f)); meta = next(g); n = sum(1 for _ in g)
    return n, meta


def cmd_kit():
    fa = json.load(open(FA))
    KIT.mkdir(parents=True, exist_ok=True)
    items = []; missing = []
    for i, s in c21():
        short = s.split('/')[-1]
        for k in (0, 2):
            rec = fa['points'][str(k)]['recordings'][s]
            mj = VD / ('%s_p%d.json' % (short, k)); fj = VD / ('%s_p%d_futures_sysm.json' % (short, k))
            ent = dict(recording=short, scene=s, dev_index=i, point='+%d' % k, columns=COLS,
                       rows={'ours': 'SYS_A0 (sys/belief3/SYS, sample 0; = SYS-M future 1)', 'naive physics': 'NAIVE (sys/naive, sample 0)',
                             'base video model': 'BASE Wan2.1-VACE-1.3B, seed 0, no LoRA (read-out frame of jobs/run_video/clips)',
                             'frozen memory': 'last look frame', 'real': 'recording (ground truth, not seen while the camera is away)'},
                       sampler='SYS-M (decision C29 = S6 of PR8; code/sys_belief_m.py); future 1 = SYS sample 0',
                       truth_per_object={str(o): v for o, v in rec['truth_scored_set'].items()},
                       truth_definition='moved (1) / stayed (0) per scored pin: features_A0 y on sys_belief2.video_set (A6); '
                                        'equal to T2/scores FROZEN outcome on this set: %s' % rec['truth_sources_agree'],
                       futures_sysm=dict(member_ids=rec['member_index'], mass_norm=rec['mass_norm'], moved_object_ids=rec['moved_object_ids'],
                                         equals_true_joint_outcome=rec['equals_truth'], any_future_equals_truth=rec['any_future_equals_truth'],
                                         npz='sys/belief3/SYSM/p%d/%s_K4.npz' % (k, rec['item'])),
                       files={}, missing=[])
            d = Path(short) / ('p%d' % k)
            if mj.exists():
                m = json.load(open(mj))
                ent['slow_motion'] = dict(factor=m['slow_factor'], rule='v2b (demo/tier0_v2/README.md)', slowed_frames=m['slowed_frames'])
                ent['column_outcome_per_object'] = {'naive physics': {str(a): b for a, b in m['state_calls']['naive physics'].items()},
                                                    'ours': {str(a): b for a, b in m['state_calls']['ours'].items()},
                                                    'frozen memory': None, 'base video model': None, 'real': ent['truth_per_object']}
                ent['column_outcome_note'] = 'sampled physics state (npz moved-vector), not a read-out of the pictures; no state for frozen memory / base video'
                ent['sources'] = m['sources']
                for name in m['files']:
                    tgt = 'composite.mp4' if name == '%s_p%d.mp4' % (short, k) else name.split('_p%d_' % k)[1]
                    put(VD / name, KIT / d / tgt)
                    ent['files'][tgt] = dict(path=str(d / tgt), frames=m['video_frames'], duration_s=round(m['video_frames'] / FPS, 3),
                                             sha256=sha(KIT / d / tgt), source=str(VD / name))
            else:
                ent['missing'].append('composite and column videos (no trajectory pictures of NAIVE / SYS sample 0 for this recording)')
            if fj.exists():
                m = json.load(open(fj))
                assert m['member_ids'] == rec['member_index'] and m['equals_true_joint_outcome'] == rec['equals_truth']
                put(VD / fj.name.replace('.json', '.mp4'), KIT / d / 'futures_sysm.mp4')
                ent['files']['futures_sysm.mp4'] = dict(path=str(d / 'futures_sysm.mp4'), frames=m['video_frames'],
                                                        duration_s=round(m['video_frames'] / FPS, 3), sha256=sha(KIT / d / 'futures_sysm.mp4'),
                                                        source=str(VD / fj.name.replace('.json', '.mp4')), labels='future j (mass = mass_norm); '
                                                        '"= true joint outcome" YES / no; columns real | futures 1-4')
                ent.setdefault('slow_motion', dict(factor=m['slow_factor'], rule='v2b', slowed_frames=m['slowed_frames']))
            else:
                ent['missing'].append('SYS-M four-futures video (rendered on the login node only for the first 6 C21 recordings)')
            if ent['missing']:
                missing.append('%s +%d: %s' % (short, k, '; '.join(ent['missing'])))
            items.append(ent)
    d21 = dev_list()
    cap = dict(kit='demo kit v1 (DK1, %s)' % time.strftime('%F %T %Z'), fps=FPS, codec='H.264 yuv420p',
               selection='decision C21: dev indices 0, 5, ..., 115 of the sorted development list (24 recordings), points +0 and +2; never by looks',
               hero_candidates=dict(rule='C21 "several futures": dev indices 0, 30, 60, 90', recordings=[d21[i].split('/')[-1] for i in (0, 30, 60, 90)]),
               failure_cases=dict(rule=fa['failure_rule'], file='FAILURE_CASES.md', list=fa['failure_cases']),
               renderer_note='"ours" and "naive physics" are Tier 0 scene-memory renders of sampled physics states (no video model); known '
                             'defects in demo/tier0_v2/README.md (lost pin textures, pose jump at the first trajectory frame)',
               items=items, missing=missing)
    json.dump(cap, open(KIT / 'captions.json.tmp', 'w'), indent=1); os.replace(KIT / 'captions.json.tmp', KIT / 'captions.json')
    fl = ['# Failure cases (demo kit v1)', '', 'Rule (DK1 card, step 3; chosen by rule, never by looks): %s.' % fa['failure_rule'],
          'Computed by code/dk1_kit.py from the SYS-M npz files (demo/dk1/futures_all.json). Note: decision C21 wrote a different failure rule '
          '(the 4 recordings with the lowest per-recording read-out accuracy of the system at +0); this list follows the card.', '',
          '| dev index | recording | point | in kit with SYS-M futures video |', '|---|---|---|---|']
    have = {(e['recording'], e['point']): 'futures_sysm.mp4' in e['files'] for e in items}
    for f in fa['failure_cases']:
        fl.append('| %d | %s | +%d | %s |' % (f['dev_index'], f['recording'], f['point'], 'yes' if have[(f['recording'], '+%d' % f['point'])] else 'no'))
    fl += ['', '%d of %d (recording, point) pairs.' % (len(fa['failure_cases']), 2 * len(c21()))]
    (KIT / 'FAILURE_CASES.md').write_text('\n'.join(fl) + '\n')
    json.dump(dict(rule=fa['failure_rule'], cases=fa['failure_cases']), open(KIT / 'failure_cases.json', 'w'), indent=1)
    (KIT / 'CLAIMS_AND_LIMITS.md').write_text(claims_md() + '\n')
    print('kit items', len(items), 'missing', len(missing))


def cmd_check():
    cap = json.load(open(KIT / 'captions.json'))
    lines = []; bad = 0; listed = set()
    for e in cap['items']:
        for name, f in e['files'].items():
            p = KIT / f['path']; listed.add(f['path'])
            n, meta = ff_frames(p); mb = p.stat().st_size / 2 ** 20
            ok = (meta.get('codec', '').startswith('h264') and meta.get('pix_fmt', '').startswith('yuv420p') and mb < 50 and n == f['frames']
                  and abs(meta.get('duration', 0) - f['duration_s']) < 0.1 and sha(p) == f['sha256'])
            bad += not ok
            lines.append('%s %s codec=%s pix=%s frames=%d (captions %d) duration=%.2f s (captions %.2f) %.2f MB' % (
                'OK ' if ok else 'BAD', f['path'], meta.get('codec'), meta.get('pix_fmt'), n, f['frames'], meta.get('duration', 0), f['duration_s'], mb))
    on_disk = {str(p.relative_to(KIT)) for p in KIT.rglob('*.mp4')}
    extra, absent = sorted(on_disk - listed), sorted(listed - on_disk)
    tot = sum(p.stat().st_size for p in KIT.rglob('*') if p.is_file())
    lines += ['', 'mp4 files: %d checked, %d bad' % (len(listed), bad), 'on disk but not in captions.json: %s' % (extra or 'none'),
              'in captions.json but not on disk: %s' % (absent or 'none'), 'total kit size: %.1f MB (%d bytes)' % (tot / 2 ** 20, tot)]
    (KIT / 'CHECKS.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-5:]))
    sys.exit(1 if bad or extra or absent else 0)


if __name__ == '__main__':
    {'truth': cmd_truth, 'old': cmd_old, 'kit': cmd_kit, 'check': cmd_check}[sys.argv[1]]()
