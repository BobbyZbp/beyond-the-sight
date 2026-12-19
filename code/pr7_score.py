"""Card PR7 step 3 (unblinding): join probes/pr7/labels_blind.csv (sha256 in labels_blind.sha256, saved before this ran) with
probes/pr7/key.csv. Prints per row: confusion table (blind label x read-out call), agreement on STAYED/MOVED sheets with Wilson 95 %,
Cohen's kappa, GONE/ALTERED and UNSURE shares with the read-out's calls on them, the fixed reading, and the disagreeing sheets.
Writes probes/pr7/scored.csv (new file). Sensitivity line: agreement without sheets noted as a GLOBAL (whole-frame) shift.
    python pr7_score.py
"""
import csv
import math
from collections import Counter

P = '/pscratch/sd/b/bobby/rfr_b/oov2/probes/pr7/'


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float('nan')
    po = sum(a == b for a, b in pairs) / n
    la, lb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(la[c] * lb[c] for c in ('STAYED', 'MOVED')) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def agree(rows, tag):
    sm = [r for r in rows if r['label'] in ('STAYED', 'MOVED')]
    pairs = [(r['label'], r['call']) for r in sm]
    k = sum(a == b for a, b in pairs); n = len(pairs); lo, hi = wilson(k, n)
    print('  %s: agreement %d/%d = %.3f (Wilson95 %.3f-%.3f), kappa %.3f' % (tag, k, n, k / n if n else float('nan'), lo, hi, kappa(pairs)))
    return (k / n if n else float('nan'))


def main():
    lab = {r['sheet']: r for r in csv.DictReader(open(P + 'labels_blind.csv'))}
    key = list(csv.DictReader(open(P + 'key.csv')))
    assert set(lab) == {k['sheet'] for k in key}
    out = []
    for k in key:
        l = lab[k['sheet']]
        out.append(dict(sheet=k['sheet'], row=k['row'], scene=k['scene'], object=k['object'], label=l['label'],
                        call='MOVED' if int(k['call_moved']) else 'STAYED', frac=k['frac'], note=l['note']))
    with open(P + 'scored.csv', 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); [w.writerow(r) for r in out]
    for row in ('BASE', 'LORA_D'):
        R = [r for r in out if r['row'] == row]
        print('ROW %s: %d sheets, %d recordings' % (row, len(R), len({r['scene'] for r in R})))
        print('  label \\ call   STAYED MOVED')
        for L in ('STAYED', 'MOVED', 'GONE/ALTERED', 'UNSURE'):
            print('  %-13s %6d %5d' % (L, sum(r['label'] == L and r['call'] == 'STAYED' for r in R), sum(r['label'] == L and r['call'] == 'MOVED' for r in R)))
        a = agree(R, 'STAYED/MOVED sheets')
        agree([r for r in R if 'GLOBAL' not in r['note']], 'without GLOBAL-shift sheets')
        ga = sum(r['label'] == 'GONE/ALTERED' for r in R) / len(R); un = sum(r['label'] == 'UNSURE' for r in R) / len(R)
        print('  GONE/ALTERED share %.3f, UNSURE share %.3f' % (ga, un))
        print('  fixed reading (agreement >= 0.90 and GONE/ALTERED <= 0.10):', 'usable' if (a >= 0.90 and ga <= 0.10) else 'NOT met')
        for r in R:
            if r['label'] in ('STAYED', 'MOVED') and r['label'] != r['call']:
                print('    DISAGREE label=%s call=%s frac=%s %s | %s' % (r['label'], r['call'], r['frac'], r['sheet'], r['note']))
            if r['label'] in ('GONE/ALTERED', 'UNSURE'):
                print('    %s call=%s frac=%s %s | %s' % (r['label'], r['call'], r['frac'], r['sheet'], r['note']))


if __name__ == '__main__':
    main()
