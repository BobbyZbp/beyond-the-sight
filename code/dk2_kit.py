"""DK2 (commander messages DK2 + addendum; decision C42 on verifier V18): demo kit v2, regenerated in place. ONE process.
First, once: every file of kit v1 is COPIED to demo_kit/v1_superseded/ (same relative paths) and captions.json to captions_v1.json.
Then the kit files are rewritten from demo/dk1/videos_v2 (made by code/dk2_demo.py: C42 on-screen headers, unclipped notes) and
from the npz-derived demo/dk1/futures_all.json (code/dk1_kit.py truth). Numbers: only npz / side files / decision.md / report text.
    python dk2_kit.py kit     (env/rfr)
    python dk2_kit.py check   (env/video) every mp4 listed in captions.json (codec, pix_fmt, < 50 MB, frames, duration, sha256);
                              kit mp4 files (v1_superseded/ excluded) against captions.json both ways; total size -> CHECKS.txt
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dk1_kit as K  # noqa: E402

OO = K.OO
KIT = K.KIT
V2 = Path(OO) / 'demo/dk1/videos_v2'
SUP = KIT / 'v1_superseded'
RS = Path(OO) / 'jobs/run_sys'
FF = '/pscratch/sd/b/bobby/rfr_b/env/video/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
FPS = 30
HEAD = {'real': 'real', 'frozen memory': 'frozen memory',
        'base video model': 'base video model (VACE-1.3B, seed 0, read-out frame)',
        'naive physics': 'naive physics', 'ours': 'ours: scene-memory render of a sampled state (no video model)'}
LORA_CAP = ('video model with a state-conditioned adapter (render-LoRA); a blind audit found it erases or alters most objects that '
            'should fall')
def _c44():
    t = open(OO + '/decision.md').read(); s = t[t.index('\n## C44 '):]; s = re.sub(r'\s+', ' ', s[1:].split('\n## ')[0])
    a = s.index('scene_00280 (.333)'); txt = s[a:s.index('sorted order decides).', a) + len('sorted order decides).')]
    return txt, re.findall(r'(scene_\d{5})', txt)


C21_TEXT, C21_FAIL = _c44()
assert C21_FAIL == ['scene_00280', 'scene_00084', 'scene_00159', 'scene_00197'], C21_FAIL
SLOW = ('4x slow motion (each frame shown 4 times), rule v2b: frames c-5 .. c+15 clipped to the camera-away period, where c is the '
        'TRUE contact frame (the first labelled frame in which a scored pin is more than 2 cm from its first labelled position; a '
        'label after t_turn). It sets the timing of every column (which frames are repeated), not any pixel of any column.')


def copy_v1():
    if SUP.exists():
        return
    tmp = KIT / 'v1_superseded.tmp'
    files = [p for p in KIT.rglob('*') if p.is_file() and p.relative_to(KIT).parts[0] not in ('v1_superseded', 'v1_superseded.tmp')]
    for p in files:
        d = tmp / p.relative_to(KIT); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d)
    (tmp / 'README.md').write_text('Kit v1 (DK1), copied here unchanged before kit v2 was written (decision C42; verifier V18 found v1 NOT YET '
                                   'to be shown: headers, claims text, failure-case rule). Do not show. %s\n' % time.strftime('%F %T'))
    os.replace(tmp, SUP)
    if not (KIT / 'captions_v1.json').exists():
        shutil.copy2(SUP / 'captions.json', KIT / 'captions_v1.json')


def place(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp'); shutil.copyfile(src, tmp); os.replace(tmp, dst)


def lora_clip(scene, k):
    sn = scene.replace('/', '__')
    for f in range(5):
        d = RS / ('cv750_f%d' % f) / 'clips_CV750_SYS' / ('p%d' % k) / sn / 'sample0_seed0'
        if (d / 'FINISHED').exists() and (d / 'clip.mp4').exists():
            return d, 'CV750_SYS: system state SYS_A0 sample 0 (the state shown by "ours"), step-750 adapter of fold %d' % f
    d = RS / 'f0' / 'clips_PILOT750' / ('p%d' % k) / sn / 'sample0_seed0'
    if (d / 'FINISHED').exists() and (d / 'clip.mp4').exists():
        return d, 'PILOT750: ground-truth end state (fold-0 pilot), step-750 adapter of fold 0'
    return None, None


def probe(f):
    r = subprocess.run([FF, '-hide_banner', '-threads', '1', '-i', str(f), '-f', 'null', '-'], capture_output=True, text=True).stderr
    n = int(re.findall(r'frame=\s*(\d+)', r)[-1]); fps = float(re.findall(r'(\d+(?:\.\d+)?) fps', r)[0])
    return n, fps


def norm(s):
    return re.sub(r'\s+', ' ', s)


def dec_quote(sec, a, b=None):
    t = open(OO + '/decision.md').read(); i = t.index('\n## %s ' % sec); s = t[i + 1:]; s = norm(s[:s.index('\n## ')] if '\n## ' in s else s)
    j = s.index(a)
    return s[j:s.index(b, j) + len(b)] if b else a


def claims(n_rec, n_fut, n_lora):
    base = K.claims_md().replace('(demo kit v1)', '(demo kit v2)')
    base = base.replace(', and the rates in Table "video" of the report are v2 calls, not verified object motion', ' [...]')
    assert 'Table "' not in base
    old = '> No main or gate verdict exists yet.\n\n(report/common/body.tex line 98)\n\n'   # superseded by C44 (verdicts now exist)
    assert old in base; base = base.replace(old, '')
    v19 = open(OO + '/reports_w/V19_verify_video_rows_v4.md').read()
    v19s = [norm(x) for x in re.findall(r'"([^"]+)"', [l for l in v19.split('\n') if l.startswith('Sentences:')][0])]
    assert len(v19s) == 3
    q = [('C43 (FOCUS order; replaces C39 (c) on the row of record)', dec_quote('C43', 'the render-LoRA row is no longer the system row of record;', 'only under C40 (c) (4).')),
         ('C40 (a)', dec_quote('C40', 'The demo kit\'s "ours" column is the scene-memory render (Tier 0);', 'renders the returned scene correctly.')),
         ('C37 (v4 re-read of scene-memory renders, C26b (2))', dec_quote('C37', 'C26b (2): ground-truth renders H .985 / F .0016; SYS .973 / .002; NAIVE .977 / .005: MET.')),
         ('C40a (the sentence allowed in the report, verbatim)', dec_quote('C40a', 'At step 750 resting pins stay in place', 'erased or altered.'))]
    q += [('C44 / reports_w/V19_verify_video_rows_v4.md, allowed sentence (%s)' % w, s) for w, s in zip(('Main', 'Gate', 'Renderer'), v19s)]
    out = [base.rstrip('\n'), '', '## From decision.md (copied verbatim; whitespace joined)', '']
    for w, s in q:
        out += ['> %s' % s, '', '(decision.md %s)' % w, '']
    out += ['## Limits of this kit (facts about the files, not results)', '',
            '- Coverage: %d of the 24 C21 recordings have videos (composite and column files); the four-futures video exists for %d of 24; the render-LoRA column (col6_lora.mp4, separate files, never inside composite.mp4) exists for %d (recording, point) pairs, only where a step-750 clip exists. captions.json lists every missing file.' % (n_rec, n_fut, n_lora),
            '- "ours" and "naive physics" are Tier 0 scene-memory renders of sampled physics states (no video model). Known renderer defects: pin textures lost (pins painted from the memory\'s own paint), class shapes rebuilt, no motion blur, and the first trajectory frame can jump by the member\'s pose jitter (demo/tier0_v2/README.md).',
            '- The ball is drawn as a pin in 00061, 00109 and 00139: in these recordings the data set\'s labels type no object as "ball"; the ball (the object outside the scored pin list: id 5 in 00061, id 11 in 00109 and 00139) is typed "pin". This is in the labels, not in the T0 stub (the stub only turns object 1, the red pin typed "other", into a pin), so it was not changed.',
            '- The tick / cross marks judge the sampled state (the npz moved-vector of that column) against the labels, not the picture.',
            '- The "base video model" column is one held read-out frame of one seed (seed 0) of base VACE-1.3B, shown at the return; its clip is not shown.',
            '- Slow motion: ' + SLOW,
            '- 00170 +0: the "ours" state (SYS sample 0) moves pins 1, 3, 5, 6 and 7. Projected into camera A at the return frame, the sampled end positions of pins 3, 5 and 6 (and of the ball) lie outside the image, and pin 1 lies at the bottom edge; so the picture shows pin 4 upright, pin 7 lying and pin 1 cut at the edge. The state, not the picture, is what the marks judge.',
            '- "Coverage misses" (FAILURE_CASES.md) count pairs in which none of the four SYS-M futures equals the true joint outcome; it is not the failure-case rule of record (C21, decision C44).', '']
    return '\n'.join(out)


def cmd_kit():
    copy_v1()
    fa = json.load(open(K.FA)); d21 = K.dev_list()
    items, missing = [], []
    for i, s in K.c21():
        short = s.split('/')[-1]
        for k in (0, 2):
            rec = fa['points'][str(k)]['recordings'][s]
            mj = V2 / ('%s_p%d.json' % (short, k)); fj = V2 / ('%s_p%d_futures_sysm.json' % (short, k))
            e = dict(recording=short, scene=s, dev_index=i, point='+%d' % k, columns=list(HEAD), on_screen_headers=HEAD,
                     rows={'ours': 'SYS_A0 (sys/belief3/SYS, sample 0; = SYS-M future 1), Tier 0 scene-memory render, no video model',
                           'naive physics': 'NAIVE (sys/naive, sample 0), Tier 0 scene-memory render',
                           'base video model': 'BASE Wan2.1-VACE-1.3B, seed 0, no LoRA: one held read-out frame of the clip (jobs/run_video/clips)',
                           'frozen memory': 'last look frame', 'real': 'recording (ground truth, not seen while the camera is away)'},
                     sampler='SYS-M (decision C29 = S6 of PR8; code/sys_belief_m.py); future 1 = SYS sample 0',
                     truth_per_object={str(o): v for o, v in rec['truth_scored_set'].items()},
                     truth_definition='moved (1) / stayed (0) per scored pin: features_A0 y on sys_belief2.video_set (A6); equal to '
                                      'T2/scores FROZEN outcome on this set: %s' % rec['truth_sources_agree'],
                     futures_sysm=dict(member_ids=rec['member_index'], mass_norm=rec['mass_norm'], moved_object_ids=rec['moved_object_ids'],
                                       equals_true_joint_outcome=rec['equals_truth'], any_future_equals_truth=rec['any_future_equals_truth'],
                                       npz='sys/belief3/SYSM/p%d/%s_K4.npz' % (k, rec['item'])),
                     marks='state level: each column\'s sampled state (npz moved-vector) against the truth; not a read-out of the picture',
                     files={}, missing=[])
            dd = Path(short) / ('p%d' % k)
            if mj.exists():
                m = json.load(open(mj))
                e['slow_motion'] = dict(factor=m['slow_factor'], rule='v2b', slowed_frames=m['slowed_frames'], true_contact_frame=m['gt_contact_frame'], note=SLOW)
                e['column_outcome_per_object'] = {'naive physics': {str(a): b for a, b in m['state_calls']['naive physics'].items()},
                                                  'ours': {str(a): b for a, b in m['state_calls']['ours'].items()},
                                                  'frozen memory': None, 'base video model': None, 'real': e['truth_per_object']}
                e['sources'] = m['sources']
                for name in m['files']:
                    tgt = 'composite.mp4' if name == '%s_p%d.mp4' % (short, k) else name.split('_p%d_' % k)[1]
                    place(V2 / name, KIT / dd / tgt)
                    e['files'][tgt] = dict(path=str(dd / tgt), frames=m['video_frames'], duration_s=round(m['video_frames'] / FPS, 3),
                                           fps=FPS, sha256=K.sha(KIT / dd / tgt), source=str(V2 / name), made_by='v2 (DK2)')
            else:
                e['missing'].append('composite and column videos (no trajectory pictures yet)')
            if fj.exists():
                m = json.load(open(fj))
                assert m['member_ids'] == rec['member_index'] and m['equals_true_joint_outcome'] == rec['equals_truth']
                place(V2 / fj.name.replace('.json', '.mp4'), KIT / dd / 'futures_sysm.mp4')
                e['files']['futures_sysm.mp4'] = dict(path=str(dd / 'futures_sysm.mp4'), frames=m['video_frames'], fps=FPS,
                                                      duration_s=round(m['video_frames'] / FPS, 3), sha256=K.sha(KIT / dd / 'futures_sysm.mp4'),
                                                      source=str(V2 / fj.name.replace('.json', '.mp4')), made_by='v2 (DK2)',
                                                      labels='ours, future j (mass = mass_norm), scene-memory render (no video model); '
                                                             '"= true joint outcome" YES / no')
                e.setdefault('slow_motion', dict(factor=m['slow_factor'], rule='v2b', slowed_frames=m['slowed_frames'], note=SLOW))
            else:
                e['missing'].append('SYS-M four-futures video (not rendered yet; DK2 login-node queue)')
            d, what = lora_clip(s, k)
            if d is not None:
                src = Path(OO) / 'demo/dk1/videos_v2/lora' / ('%s_p%d_col6_lora.mp4' % (short, k))
                if not src.exists():
                    src.parent.mkdir(parents=True, exist_ok=True); tmp = src.with_name('tmp_' + src.name)
                    subprocess.run([FF, '-y', '-loglevel', 'error', '-i', str(d / 'clip.mp4'), '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                    '-crf', '20', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-threads', '1', str(tmp)], check=True)
                    os.replace(tmp, src)
                place(src, KIT / dd / 'col6_lora.mp4')
                n, fps = probe(KIT / dd / 'col6_lora.mp4'); meta = json.load(open(d / 'meta.json'))
                e['files']['col6_lora.mp4'] = dict(path=str(dd / 'col6_lora.mp4'), frames=n, fps=fps, duration_s=round(n / fps, 3),
                                                   sha256=K.sha(KIT / dd / 'col6_lora.mp4'), source=str(d / 'clip.mp4'), caption=LORA_CAP,
                                                   what=what, row=meta.get('row'), lora=meta.get('lora'), state_root=meta.get('state_root'),
                                                   seed=meta.get('seed'), made_by='v2 (DK2)',
                                                   note='decision C40 (a): not "ours"; a separate file, never inside composite.mp4; re-encoded '
                                                        'to H.264 yuv420p, content unchanged')
            if e['missing']:
                missing.append('%s +%d: %s' % (short, k, '; '.join(e['missing'])))
            items.append(e)
    n_rec = len({e['recording'] for e in items if 'composite.mp4' in e['files']})
    n_fut = len({e['recording'] for e in items if 'futures_sysm.mp4' in e['files']})
    n_lora = sum('col6_lora.mp4' in e['files'] for e in items)
    miss_cov = fa['failure_cases']
    cap = dict(kit='demo kit v2 (DK2, %s); v1 kept in v1_superseded/ and captions_v1.json' % time.strftime('%F %T %Z'), fps=FPS,
               codec='H.264 yuv420p',
               selection='decision C21: dev indices 0, 5, ..., 115 of the sorted development list (24 recordings), points +0 and +2; never by looks',
               coverage=dict(recordings_with_videos=n_rec, recordings_with_futures_video=n_fut, lora_pairs=n_lora, of=24),
               hero_candidates=dict(rule='C21 "several futures": dev indices 0, 30, 60, 90', recordings=[d21[i].split('/')[-1] for i in (0, 30, 60, 90)]),
               ours_label=HEAD['ours'] + ' (decisions C39 (c), C40 (a))',
               lora_column=dict(file='col6_lora.mp4', caption=LORA_CAP, decision='C40 (a), C40a', count=n_lora),
               slow_motion=SLOW,
               failure_cases=dict(rule_of_record='C21: the 4 recordings with the lowest per-recording accuracy of "ours" (sample 0) at +0, '
                                                 'computed with read-out v4 (C37, C42 (4)) from the verified video-rows table',
                                  status='decision C44 (verifier V19, tables/video_rows_r4.csv): ' + C21_TEXT, list=C21_FAIL,
                                  file='FAILURE_CASES.md'),
               coverage_misses=dict(rule=fa['failure_rule'], count=len(miss_cov), of=len(items), list=miss_cov),
               items=items, missing=missing)
    json.dump(cap, open(KIT / 'captions.json.tmp', 'w'), indent=1); os.replace(KIT / 'captions.json.tmp', KIT / 'captions.json')
    have = {(e['recording'], e['point']): 'futures_sysm.mp4' in e['files'] for e in items}
    fl = ['# Demo kit v2: failure cases and coverage misses', '', '## Failure cases (rule C21)', '',
          'Rule of record (decision C21, read as C42 (4)): the 4 recordings with the lowest per-recording accuracy of "ours" (sample 0) at +0 '
          '(share of objects whose moved / stayed call agrees with ground truth), ties broken by scene id, computed with read-out v4 '
          '(C37) from the verified video-rows table.', '',
          'Result (decision C44; verifier V19, tables/video_rows_r4.csv; copied, not computed here): ' + C21_TEXT, '',
          '| recording | point | composite in kit |', '|---|---|---|'] + [
          '| %s | +0 | %s |' % (r, 'yes' if any(e['recording'] == r and e['point'] == '+0' and 'composite.mp4' in e['files'] for e in items) else 'no (in the render queue)')
          for r in C21_FAIL] + ['',
          '## Coverage misses', '',
          'A stated count, not the failure-case list: %d of %d C21 (recording, point) pairs in which none of the four SYS-M futures moves '
          'exactly the truly moved scored pins (computed by code/dk1_kit.py from the SYS-M npz files; demo/dk1/futures_all.json).'
          % (len(miss_cov), len(items)), '',
          '| dev index | recording | point | four-futures video in kit |', '|---|---|---|---|']
    for f in miss_cov:
        fl.append('| %d | %s | +%d | %s |' % (f['dev_index'], f['recording'], f['point'], 'yes' if have[(f['recording'], '+%d' % f['point'])] else 'no'))
    (KIT / 'FAILURE_CASES.md').write_text('\n'.join(fl) + '\n')
    json.dump(dict(failure_cases_rule_C21=dict(source='decision C44', list=C21_FAIL, text=C21_TEXT), coverage_misses=dict(rule=fa['failure_rule'], cases=miss_cov)),
              open(KIT / 'failure_cases.json', 'w'), indent=1)
    (KIT / 'CLAIMS_AND_LIMITS.md').write_text(claims(n_rec, n_fut, n_lora) + '\n')
    print('kit v2: items %d; recordings with videos %d, futures %d, lora pairs %d; missing %d' % (len(items), n_rec, n_fut, n_lora, len(missing)))


def cmd_check():
    import imageio_ffmpeg  # noqa: F401  (env/video)
    cap = json.load(open(KIT / 'captions.json'))
    lines = []; bad = 0; listed = set()
    for e in cap['items']:
        for name, f in e['files'].items():
            p = KIT / f['path']; listed.add(f['path'])
            n, meta = K.ff_frames(p); mb = p.stat().st_size / 2 ** 20
            ok = (meta.get('codec', '').startswith('h264') and meta.get('pix_fmt', '').startswith('yuv420p') and mb < 50 and n == f['frames']
                  and abs(meta.get('duration', 0) - f['duration_s']) < 0.15 and K.sha(p) == f['sha256'])
            bad += not ok
            lines.append('%s %s codec=%s pix=%s frames=%d (captions %d) duration=%.2f s (captions %.2f) %.2f MB' % (
                'OK ' if ok else 'BAD', f['path'], meta.get('codec'), meta.get('pix_fmt'), n, f['frames'], meta.get('duration', 0), f['duration_s'], mb))
    on_disk = {str(p.relative_to(KIT)) for p in KIT.rglob('*.mp4') if p.relative_to(KIT).parts[0] != 'v1_superseded'}
    extra, absent = sorted(on_disk - listed), sorted(listed - on_disk)
    tot = sum(p.stat().st_size for p in KIT.rglob('*') if p.is_file())
    sup = sum(p.stat().st_size for p in SUP.rglob('*') if p.is_file()) if SUP.exists() else 0
    lines += ['', 'kit v2 (%s): mp4 files %d checked, %d bad' % (time.strftime('%F %T'), len(listed), bad),
              'on disk (outside v1_superseded/) but not in captions.json: %s' % (extra or 'none'),
              'in captions.json but not on disk: %s' % (absent or 'none'),
              'total kit size: %.1f MB (%d bytes; of which v1_superseded/ %.1f MB)' % (tot / 2 ** 20, tot, sup / 2 ** 20)]
    (KIT / 'CHECKS.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-5:]))
    sys.exit(1 if bad or extra or absent else 0)


if __name__ == '__main__':
    {'kit': cmd_kit, 'check': cmd_check}[sys.argv[1]]()
