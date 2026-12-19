"""DK2 addendum 6: every number the demo kit and hero v3 print, read from the verified result tables (decision C57, C57a, C57b;
verifier V24): tables/R1_which_objects_fall.csv, R2_coverage.csv, R3_looks_real_stays_honest.csv, blind_audit_shares.csv.
No number is typed in. get() returns a dict of raw values; pct() / about() format them.
    python dk6_numbers.py      prints every value with its table, row and column
"""
import csv
import io

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
T = OO + '/tables/'


def rows(name):
    txt = ''.join(l for l in open(T + name) if not l.startswith('#'))
    return list(csv.DictReader(io.StringIO(txt)))


def one(rs, **kw):
    m = [r for r in rs if all(r[k] == v for k, v in kw.items())]
    assert len(m) == 1, (kw, len(m))
    return m[0]


def pct(x):
    return '%d %%' % round(100 * float(x))


def about(x):
    """'about 1 of N' for a share (N = the nearest whole number to 1/x)."""
    return 'about 1 of %d' % round(1 / float(x))


def get():
    R1, R2, R3 = rows('R1_which_objects_fall.csv'), rows('R2_coverage.csv'), rows('R3_looks_real_stays_honest.csv')
    BA = rows('blind_audit_shares.csv')
    V, SRC = {}, {}

    def put(key, table, row, col, val):
        V[key] = float(val); SRC[key] = '%s | %s | %s' % (table, row, col)
    for pt in ('+0', '+2'):
        s = 'p0' if pt == '+0' else 'p2'
        for rid in ('METHOD', 'BASE', 'BASE_K4', 'FROZEN_VIDEO', 'NAIVE', 'VACE14B', 'LTXV', 'LTXV4', 'P1', 'REAL'):
            m = [r for r in R1 if r['point'] == pt and r['group'] == 'ALL126' and r['row'] == rid]
            if len(m) == 1:
                for col in ('H3', 'F3', 'dprime', 'blind_shown_moved', 'blind_n_rec', 'n_rec'):
                    if m[0].get(col):
                        put('%s_%s_%s' % (rid, col, s), 'R1', '%s %s ALL126' % (pt, rid), col, m[0][col])
        cg = [r for r in R3 if r['point'] == pt and r['row'] == 'COGVX5BI2V']
        if cg:
            put('COGVX_F3_' + s, 'R3', '%s COGVX5BI2V' % pt, 'F3', cg[0]['F3']); put('COGVX_nrec_' + s, 'R3', '%s COGVX5BI2V' % pt, 'n_rec', cg[0]['n_rec'])
        for col, key in (('H3', 'SLIDE_OURS'),):
            r = one(R1, point=pt, row='LIMIT_METHOD_MOVED_NOT_FELL'); put('%s_%s' % (key, s), 'R1', '%s LIMIT_METHOD_MOVED_NOT_FELL' % pt, 'H3', r['H3'])
            put('SLIDE_nrec_' + s, 'R1', '%s LIMIT_METHOD_MOVED_NOT_FELL' % pt, 'n_rec', r['n_rec'])
            r = one(R1, point=pt, row='LIMIT_REAL_MOVED_NOT_FELL'); put('SLIDE_REAL_' + s, 'R1', '%s LIMIT_REAL_MOVED_NOT_FELL' % pt, 'H3', r['H3'])
        for rid, lev, key in (('SYS-M', 'state', 'COV_STATE'), ('METHOD', 'picture + v4', 'COV_PIC'), ('BASE', 'picture + v4', 'COV_BASE'),
                              ('RULEGATE_A0', 'state', 'COV_RULE'), ('NAIVE', 'picture + v4', 'COV_NAIVE_PIC'),
                              ('NAIVE_STATE', 'state', 'COV_NAIVE_STATE')):
            for K in ('1', '4'):
                m = [r for r in R2 if r['point'] == pt and r['row'] == rid and r['level'] == lev and r['K'] == K]
                if len(m) == 1:
                    put('%s_K%s_%s' % (key, K, s), 'R2', '%s %s %s K=%s' % (pt, rid, lev, K), 'coverage', m[0]['coverage'])
                    if m[0].get('diff_lo'):     # our method (state) minus this row, recording bootstrap interval
                        put('%s_K%s_%s_dlo' % (key, K, s), 'R2', '%s %s %s K=%s' % (pt, rid, lev, K), 'diff_lo', m[0]['diff_lo'])
                        put('%s_K%s_%s_dhi' % (key, K, s), 'R2', '%s %s %s K=%s' % (pt, rid, lev, K), 'diff_hi', m[0]['diff_hi'])
    for rid in ('T0_SYS', 'BASE', 'VACE14B', 'REAL'):
        for truth, label, key in (('moved', 'MOVED', 'BLIND_MOVED'), ('stayed', 'MOVED', 'BLIND_STAYED_MOVED'), ('moved', 'GONE_ALTERED', 'BLIND_GONE_MOVED')):
            m = [r for r in BA if r['row'] == rid and r['point'] == '+0' and r['truth'] == truth and r['label'] == label]
            if len(m) == 1:
                put('%s_%s' % (key, rid), 'blind_audit_shares', '%s +0 %s' % (rid, truth), label, m[0]['share'])
                put('BLIND_NREC_' + rid, 'blind_audit_shares', '%s +0' % rid, 'n_recordings', m[0]['n_recordings'])
    # cross-checks against the verifier's list (V24) and the commander's message: the method's row is its FIRST future
    assert pct(V['METHOD_H3_p0']) == '57 %' and pct(V['METHOD_F3_p0']) == '18 %', (V['METHOD_H3_p0'], V['METHOD_F3_p0'])
    assert V['METHOD_blind_shown_moved_p0'] == V['BLIND_MOVED_T0_SYS']
    # addendum 7 (decision C58b): the rule gate is read from RULEGATE_A0 (same filter as ours); with one future it ties ours at the
    # shortest look, and plain physics is not detectably different at either look (interval of ours-minus-row contains 0)
    assert pct(V['COV_RULE_K1_p0']) == pct(V['COV_STATE_K1_p0']) == '9 %', (V['COV_RULE_K1_p0'], V['COV_STATE_K1_p0'])
    for s in ('p0', 'p2'):
        assert V['COV_NAIVE_STATE_K1_%s_dlo' % s] <= 0 <= V['COV_NAIVE_STATE_K1_%s_dhi' % s], s
    return V, SRC


if __name__ == '__main__':
    V, S = get()
    for k in sorted(V):
        print('%-28s %8.4f   %s' % (k, V[k], S[k]))
