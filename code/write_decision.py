"""decision.md from logs/decisions.json and the gate logs (rules quoted from the FINAL PROMPT, B3-B5). python write_decision.py"""
import json, os, time
os.environ['TZ'] = 'America/New_York'; time.tzset()

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
D = json.load(open(OO + '/logs/decisions.json'))
g0a = json.load(open(OO + '/logs/g0a.json'))['p8']['undecided']
g0b = json.load(open(OO + '/logs/g0b.json'))
g0d = json.load(open(OO + '/logs/g0d.json'))
rr = json.load(open(OO + '/T3/readout_real.json'))['summary']
f = lambda r: '%+.3f [%+.3f, %+.3f]' % (r['mean'], r['lo'], r['hi'])
if os.path.exists(OO + '/T3/readout_vae.json'):
    vv = json.load(open(OO + '/T3/readout_vae.json'))['summary']
    G0C2 = ('**second half %s** (%.3f on %d readable pins after one VACE VAE pass; missing frames %d; agreement with the real-frame read-out %.3f; '
            'tables/g0c_vae.csv). **G0c %s.**' % ('PASS' if vv['pass_080'] else 'FAIL', vv['accuracy'], vv['readable_pins'], vv['missing_frames'],
                                               vv['agreement_with_real_readout'], 'PASS' if vv['g0c_pass'] else 'FAIL: the video row is INCONCLUSIVE (branch B-G0c)'))
else:
    G0C2 = '**second half PENDING** (VAE pass runs in the debug smoke job). Until it passes, the video row is not scored.'
FC = json.load(open(OO + '/T2/egb/frozen_coefs.json'))['coefs']
L = ['# oov2 decisions (dev set, 126 TRAIN recordings; every verdict EXPLORATORY: the thresholds were written after the dev numbers were seen)',
     '', 'Written %s by code/write_decision.py from logs/decisions.json (code/score.py decide). Set hash of the 126: %s.' % (time.strftime('%Y-%m-%d %H:%M %Z'), D['set_hash']), '',
     '## Gate 0', '',
     '- G0a (rule: reproduce at +8 survivors real 0.031, A0 Brier 0.110 +- 0.001, FROZEN 0.031 +- 0.001, 0/1 share 0.697 +- 0.002): **PASS**. '
     'real %.4f, A0 %.4f, FROZEN %.4f, share %.4f (tables/g0a.csv).' % (g0a['real_moved'], g0a['A0_brier'], g0a['FROZEN_brier'], g0a['A0_share_p01']),
     '- G0b (rule: >= 95 %% of +8 survivor pins valid at t_return and within 2 cm and 45 deg of the four-mask fit; valid-only real rate within 0.01 of 0.031): **%s**. '
     '%d of %d agree (%.3f); %d turn fits below 0.6 counted as not agreeing; real rate among them %.4f (tables/g0b.csv).' % (
         g0b['G0b'], g0b['agree'], g0b['n_pins'], g0b['share_agree'], g0b['left_out']['turn_fit'], g0b['real_rate_valid_and_agree']),
     '- G0c (rule: read-out accuracy >= 0.80 on the real t_return frames of the 126 AND on the same frames after one VACE VAE pass): '
     '**first half PASS** (%.3f on %d readable pins of %d, tables/g0c_real.csv); %s' % (rr['accuracy'], rr['readable_pins'], rr['scored_pins'], G0C2),
     '- G0d (rule: 126 items x 3 points, N 1000, weights sum to 1; otherwise that row is PAUSED): A0 and STEPB2M **complete**; '
     'B2 (N 1, a point forecast) and ORACLE (N 500) **PAUSED** by the literal rule (tables/g0d.csv). Neither enters a decision rule. '
     'Accepted by Bobby (correction of 2026-12-09 13:30 ET): their curve-file Brier numbers may be quoted only as background, labelled as such.', '']
F2 = D['F2']
L += ['## F2 (the physics teacher and the learned rollout over-animate pins seen at rest after the look)', '',
      '- Rule: "F2 CONFIRMED: FROZEN - T on +8 survivors has a CI below -0.02 for both moved and fell, where T is the physics teacher in force (A0 ...). '
      'NOT CONFIRMED: the CI includes 0. Otherwise WEAK."',
      ('- T = A0. ' + ('Branch B-C2: T1c (A0N4000: N 4000; the forecaster has no command-line option for its resample-move count (2), so only N changed) does not meet rule C '
                       '(section C), so A0 stays the teacher in force; A0N4000 is reported as a robustness row at +0, +2, +8. '
                       if 'C_A0N4000' in D and not D['C_A0N4000']['verdict'].startswith('EXPLAINS') else
                       'Branch B-C1: T1c meets rule C; F2 must be re-tested against A0N4000. ' if 'C_A0N4000' in D else
                       '(T1c not scored yet.) ')
       + 'FROZEN - A0, +8 survivors (%d recordings): moved %s, fell %s.' % (F2['moved']['n'], f(F2['moved']), f(F2['fell']))),
      '- **Verdict: F2 %s (EXPLORATORY).** Gate branches: none needed (G0a, G0b pass).' % F2['verdict'], '']
for tag in ('M_EGB-T', 'M_EGB-L'):
    if tag not in D:
        continue
    M = D[tag]
    L += ['## %s (an evidence-gated belief on %s)' % (tag[2:], M['teacher']), '',
          '- Rule (B5 "M"): at +8 (all pins) EGB - best{%s recalibrated (cross-fitted Platt), CLIMRANK, FROZEN} on fell has a CI entirely below -0.01; '
          'on moved the mean difference is at most +0.01; at +0 and +2 EGB - %s is at most +0.01 for moved and fell (Holm); the energy-score difference '
          'EGB - %s has a CI below 0 and the outside-rate is closer to 0.118; all for all 3 seeds. WEAK-GO: the fell CI below 0 but not below -0.01.' % (M['teacher'], M['teacher'], M['teacher']),
          '- Best comparator at +8 (all pins, per-recording mean): fell = %s, moved = %s. Means: %s.' % (
              M['best_fell'], M['best_moved'], '; '.join('%s moved %.4f fell %.4f' % (k, v['brier'], v['brier_fell']) for k, v in M['comparator_means_p8'].items())), '']
    L += ['| seed | fell vs best (CI < -0.01?) | moved vs best (mean <= +0.01?) | +0/+2 non-inferior (Holm, 4 tests) | energy score EGB - teacher | outside-rate EGB / teacher |', '|---|---|---|---|---|---|']
    for e, v in M['seeds'].items():
        j = v['joint']
        es = f(j['es_diff']) if j.get('es_diff') else 'not computed'
        L.append('| %s | %s %s | %+.4f %s | %s | %s | %s |' % (
            e, f(v['fell_vs_best']), 'yes' if v['ok_fell'] else 'no', v['moved_vs_best']['mean'], 'yes' if v['ok_moved'] else 'no',
            ', '.join('%s %s %+.3f [%+.3f, %+.3f]%s' % (t['point'], t['target'], t['mean'], t['lo'], t['hi'], '' if t['rejected'] else ' (not shown)') for t in v['early_noninferiority']),
            es + (' yes' if j.get('ok') else ' no' if j.get('ok') is False else ''),
            '%.3f / %.3f' % (j['outside_egb'], j['outside_teacher']) if 'outside_egb' in j else ''))
    L += ['', 'The joint criterion names no point. Above it is read at +8 (where the fell and moved criteria sit). At +0 and +2:', '',
          '| seed and point | energy score EGB - teacher | outside-rate EGB / teacher | met? |', '|---|---|---|---|']
    for k, v in M.get('joint_at_0_and_2', {}).items():
        L.append('| %s | %s | %.3f / %.3f | %s |' % (k, f(v['es_diff']), v['outside_egb'], v['outside_teacher'], 'yes' if v['ok'] else 'no'))
    te = 'A0' if tag == 'M_EGB-T' else 'STEPB2M'
    wm, wf = FC['%s|p8|moved|survivor' % te]['w'][1], FC['%s|p8|fell|survivor' % te]['w'][1]
    L += ['', '- **Verdict (reading fixed by Bobby): %s %s, branch B-M-NO-GO.** The joint condition must hold at +0, +2 and +8.' % (tag[2:], M['verdict_if_joint_read_at_every_point']),
          '- How the reading was fixed: the rule did not name a point. Bobby fixed the reading on 2026-12-09 13:30 ET, AFTER both readings had been '
          'computed and seen (decision.md of 04:41 ET showed both; kept as logs/decision_0441_before_ruling.md). Because both results were seen before '
          'the decision, the stricter reading was taken: choosing the looser one after seeing that it gives GO would favour the hypothesis.',
          '- Secondary result (EXPLORATORY, not the verdict): with the joint condition read at +8 only, %s would be %s.' % (tag[2:], M['verdict']),
          '- EGB is reported as an analysis tool, not a method. Coefficient on logit(q) for +8 survivors in the fit on all 126 '
          '(T2/egb/frozen_coefs.json): moved %+.2f, fell %+.2f%s.' % (wm, wf, (', i.e. on +8 survivors the calibrated belief barely uses the %s share q' % te) if max(abs(wm), abs(wf)) < 0.15 else ''),
          '- What EGB adds: its marginals are a cross-fitted calibration of the teacher (Platt-like with three evidence features); what it adds beyond a '
          'calibration is a set of joint, renderable samples (one consistent state per member). Exceptions to the marginal guard are logged per pin in '
          'T2/egb/<row>/p<k>/_egb_log.json.', '']
L += ['## C (mechanism of F2 for the teacher)', '',
      '- Rule (B5): a variant explains part of F2 when its survivor over-prediction at +8 is at most 50 % of A0\'s, the paired CI of (variant - A0) '
      'is entirely below 0, and movers\' Brier is not worse than A0\'s by more than 0.01. A variant with median unique_final under 10 is INCONCLUSIVE.']
for k, v in D.items():
    if k == 'C':
        L += ['- %s' % v['verdict']]
    elif k.startswith('C_'):
        L += ['- %s: over-prediction %.3f (A0 %.3f; 50 %% = %.3f); variant - A0 %s; movers Brier - A0 %s; median unique_final %s. **%s.**' % (
            k[2:], v['overprediction'], v['A0_overprediction'], 0.5 * v['A0_overprediction'], f(v['paired']),
            '%+.4f' % v['movers_brier_minus_A0'] if v['movers_brier_minus_A0'] is not None else 'n/a', v['median_unique_final'], v['verdict'])]
L += ['']
L += ['## F1 (video world models under-animate)', '',
      '- Rule (B5): CONFIRMED when at +0 (all pins) the video recall of really-moved pins (p >= 0.5) is at most half of A0\'s recall, with the '
      'paired CI of (A0 - video) above 0, AND at +8 the video\'s mean p on survivors is within +-0.03 of the real rate. If the video\'s moved '
      'Brier at +0 is within +-0.02 of A0\'s (CI inside): "video tracks the unseen chain" (F1 dead).']
IN = json.load(open(OO + '/logs/readout_instrument.json'))
g = lambda k: '%.3f [%.3f, %.3f] (%d pins)' % (IN[k]['value'], IN[k]['lo'], IN[k]['hi'], IN[k]['n_pins'])
L += ['', '### Amendment A-F1 (Bobby, CORRECTION 3 item 4, 2026-12-09 16:30 ET; written here 17:34 ET, BEFORE any video row was scored)', '',
      '- Reason: the video row is read by the E3 read-out, which errs on real frames too; the video must be compared with the same instrument.',
      '- (a) The read-out on the REAL t_return frames (T3/readout_real.json; tables/readout_instrument.csv; bootstrap over recordings, 10,000, default_rng(0)):',
      '  - recall on really-moved pins: +0 all %s; +2 survivors %s, movers %s; +8 survivors %s, movers %s.' % (
          g('0|all|recall_moved'), g('2|undecided|recall_moved'), g('2|visible|recall_moved'), g('8|undecided|recall_moved'), g('8|visible|recall_moved')),
      '  - moved-call rate: +0 all %s; +2 survivors %s, movers %s; +8 survivors %s, movers %s.' % (
          g('0|all|moved_call_rate'), g('2|undecided|moved_call_rate'), g('2|visible|moved_call_rate'), g('8|undecided|moved_call_rate'), g('8|visible|moved_call_rate')),
      '  - (At +0 every pin is a survivor, so "all" = survivors there. One of the 1008 pins is unreadable: scene 00169 pin 4, a +8 mover that '
      'really moved; its camera-A mask at t_turn has 2 pixels, under the rule\'s 15-pixel minimum after erosion.)',
      '- (b) F1 CONFIRMED now needs the original conditions AND both same-instrument conditions: at +0, video recall <= half of the read-out\'s '
      'recall on the real frames of the same pins, with the paired CI of (real read-out - video) above 0; at +8 survivors, video mean p within '
      '+-0.03 of the read-out\'s moved-call rate on the real frames of the same survivor pins.',
      '- (c) If the read-out\'s recall on real movers at +0 is below 0.5, F1 is INCONCLUSIVE (instrument), whatever the video does. '
      'Measured: %.3f, so (c) does not fire.' % IN['0|all|recall_moved']['value'],
      '- NOTE written before scoring: at +8 survivors the real rate is %.3f and the read-out\'s moved-call rate on real frames is %.3f; they '
      'differ by %.3f > 0.06, so no video mean p can be within +-0.03 of both. Under (b) as written, F1 cannot be CONFIRMED on this dev set, '
      'whatever the video does. Applied as written; flagged to Bobby.' % (0.0311, IN['8|undecided|moved_call_rate']['value'], IN['8|undecided|moved_call_rate']['value'] - 0.0311), '']
F1 = D.get('F1', {})
if 'recall_p0' in F1:
    r = F1['recall_p0']; s8 = F1['survivors_p8']; br = F1['brier_p0_video_minus_A0']
    L += ['- Video row: Wan2.1-VACE-1.3B, K = 4 samples per pin (seeds 0-3), read out by the E3 rule (G0c PASS). Pins the read-out could read only.',
          '- +0 recall of really-moved pins (%d pins, %d recordings): A0 %.3f, video %.3f; A0 - video %s; half of A0 = %.3f -> %s.' % (
              r['n_moved_pins'], r['n_rec'], r['A0'], r['VIDEO'], f(r['diff_A0_minus_video']), 0.5 * r['A0'], 'met' if F1['recall_criterion'] else 'not met'),
          '- +8 survivors (%d pins): video mean p %.3f, real %.3f -> %s.' % (s8['n_pins'], s8['video_mean_p'], s8['real_rate'], 'within 0.03' if s8['within_003'] else 'outside 0.03'),
          '- +0 moved Brier, video - A0: %s -> %s.' % (f(br) if br else 'n/a', 'inside +-0.02 (F1 dead)' if F1['dead'] else 'not inside +-0.02'),
          '- Same instrument (A-F1): +0 recall on the same really-moved pins, real read-out %.3f vs video %.3f; real read-out - video %s -> %s. '
          '+8 survivors: read-out on real frames %.3f vs video mean p %.3f (%d pins) -> %s.' % (
              F1['same_instrument_p0']['readout_real'], F1['same_instrument_p0']['VIDEO'], f(F1['same_instrument_p0']['diff_readout_minus_video']),
              'met' if F1['same_instrument_criterion_p0'] else 'not met', F1['same_instrument_p8']['readout_call_rate_real'],
              F1['same_instrument_p8']['video_mean_p'], F1['same_instrument_p8']['n_pins'], 'within 0.03' if F1['same_instrument_p8']['within_003'] else 'outside 0.03'),
          '- Verdict under the original rule alone (before A-F1): %s.' % F1['original_rule_verdict'],
          '- **Verdict (with A-F1): F1 %s.**' % F1['verdict'], '']
else:
    L += ['- %s' % F1.get('verdict', 'PENDING: video row not scored yet (see STATE.md for job ids).'), '']
# ---- methods (AUTONOMY ORDER): rules written before each test (METHOD_RULES.md, quoted verbatim) and their results
L += ['', '## Methods (AUTONOMY ORDER, 2026-12-09 21:00 ET): pre-written win rules and results (EXPLORATORY: dev set)', '',
      'Rules quoted verbatim from METHOD_RULES.md (append-only; each written before its first test). Variants tried: logs/method_variants.jsonl.', '']
L += ['> ' + x for x in open(OO + '/METHOD_RULES.md').read().splitlines()]
L += ['']
for key in sorted(k for k in D if k[:3] in ('M1_', 'M2_', 'M4_')):
    m = D[key]
    if 'seeds' not in m:
        L += ['### %s: %s' % (key, m['verdict']), '', 'Rule: %s. Source: logs/decisions.json.' % m.get('rule', ''), '']
        continue
    L += ['### %s: %s' % (key, m['verdict']), '', 'Strongest baseline per point and metric: %s.' % m['strongest_baseline'], '',
          '| seed | W1 fell +8 vs best (CI) | W2 moved +8 vs best | W3 +0/+2 non-inferior (Holm) | W4 ES - teacher +0 | +2 | +8 | outside method/teacher +8 |',
          '|---|---|---|---|---|---|---|---|']
    for e, v in m['seeds'].items():
        a1, b1, j = v['W1_fell_p8_vs_best'], v['W2_moved_p8_vs_best'], v['W4_joint']
        fj = lambda x: '%+.4f [%+.4f, %+.4f]' % (x['es_minus_teacher']['mean'], x['es_minus_teacher']['lo'], x['es_minus_teacher']['hi']) if x.get('es_minus_teacher') else 'n/a'
        L.append('| %s | %+.4f [%+.4f, %+.4f] %s | %+.4f %s | %s | %s | %s | %s | %.3f / %.3f |' % (
            e, a1['mean'], a1['lo'], a1['hi'], 'W1' if v['ok']['W1'] else ('weak' if v['ok']['W1_weak'] else 'no'), b1['mean'], 'ok' if v['ok']['W2'] else 'no',
            'all rejected' if v['ok']['W3'] else 'not all', fj(j['+0']), fj(j['+2']), fj(j['+8']), j['+8'].get('outside_method', float('nan')), j['+8'].get('outside_teacher', float('nan'))))
    d_ = {'M2': 'tsel', 'M4': 'stack'}.get(key[:2], 'cmr')
    L += ['', 'Source: logs/decisions.json (%s); rows T2/%s/; selection T2/%s/select_*.json.' % (key, d_, d_), '']
fm3 = OO + '/T2/scores/decision_m3.json'      # METHOD_RULES M3 (GVID), scored by code/gvid.py
if os.path.exists(fm3):
    m = json.load(open(fm3)); f = lambda x: '%+.4f [%+.4f, %+.4f], %d recordings' % (x['mean'], x['lo'], x['hi'], x['n_rec'])
    L += ['### M3_GVID: %s' % m['verdict'], '', 'Seeds 0, 1 (GVID and VIDEO-S01 share generator seeds). %s' % m['note'], '',
          '- G1 +8 survivors, moved Brier GVID - VIDEO-S01: %s (%s)' % (f(m['G1_p8_survivors']), 'holds' if m['ok']['G1'] else ('weak' if m['ok']['G1_weak'] else 'fails')),
          '- G2 +8 movers: %s (%s)' % (f(m['G2_p8_movers']), 'holds' if m['ok']['G2'] else 'fails'),
          '- G3 +0 all pins: %s; one-sided p (H0: difference >= +0.01) %.4f (%s)' % (f(m['G3_p0_all']), m['G3_p0_all']['p_noninf'], 'holds' if m['ok']['G3'] else 'fails'),
          '- G4 +8 all pins: %s (%s)' % (f(m['G4_p8_all']), 'holds' if m['ok']['G4'] else 'fails'),
          '- Pins FIXED in both seeds: %s' % json.dumps(m['fixed_pins']), '',
          'Source: T2/scores/decision_m3.json, tables/gvid.csv (code/gvid.py).', '']
fb = OO + '/decision_B.md'                     # session B (2026-12-10 on): hand-written sections, appended verbatim
if os.path.exists(fb):
    L += ['', open(fb).read().rstrip('\n')]
open(OO + '/decision.md', 'w').write('\n'.join(L) + '\n')
print('decision.md written')
