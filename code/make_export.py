"""Assemble the export bundle (paper, tables, code, rules, decisions, scores, audits, operations log).

No data, clips, samples or weights. Refuses any file that looks like it holds a secret.
Usage: python3 code/make_export.py STAMP [--dest DIR]
Default dest: /global/cfs/cdirs/m4999/rfr_oov2_handoff/results_B/export/STAMP (SHARE/export is not writable for us).
"""
import argparse, glob, hashlib, os, re, shutil, sys

B = '/pscratch/sd/b/bobby/rfr_b'
OO = f'{B}/oov2'
SECRET = re.compile(rb'(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}|BEGIN [A-Z ]*PRIVATE KEY|'
                    rb'(?i:password\s*[:=]\s*\S{4,}))')
MAX_FILE = 20 * 1024 * 1024

# (destination folder, list of glob patterns relative to OO or absolute)
PLAN = [
    ('paper', ['report/latex/paper_8p.pdf', 'report/latex/paper_8p.tex', 'report/paper_8p.md',
               'report/fig1.pdf', 'report/fig_rank.pdf', 'report/fig_lora.pdf', 'report/fig2_mechanism.pdf',
               'report/fig_failures.pdf', 'report/figp_*.pdf', 'report/fig*.png']),
    ('long_version', ['report/final_report.md', 'report/appendix_A_rules.md', 'report/appendix_BCE.md',
                      'report/main_table.md', 'report/failure_cases.json', 'report/*_rule.md']),
    ('tables', ['tables/*.csv', 'tables/*.json']),
    ('decisions', ['decision.md', 'decision_B.md', 'METHOD_RULES.md', 'RULES_MERGED.md', 'methods/*.md',
                   'logs/method_variants.jsonl', 'T2/scores/decision*.json']),
    ('scores', ['T2/scores/**/*.csv', 'T2/scores/**/*.json', 'T3/*.json', 'T3/*.csv']),
    ('audits', ['audit/**/*']),
    ('code', ['code/*.py', 'code/*.sh', 'jobs/*.sh', 'jobs/*.sbatch', 'jobs/*/*.sh', 'jobs/*/*.sbatch']),
    ('test_plan', ['TEST/*.md', 'TEST/*.sh', 'TEST/*.py']),
    ('operations', [f'{B}/STATE.md', f'{B}/ledger.md', 'DAILY/*.md', 'papers/LOG.md']),
]


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stamp')
    ap.add_argument('--dest', default=None)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    dest = a.dest or f'/global/cfs/cdirs/m4999/rfr_oov2_handoff/results_B/export/{a.stamp}'
    if os.path.exists(dest) and not a.dry:
        sys.exit(f'{dest} exists; never overwrite an export (choose a new stamp)')
    rows, refused, total = [], [], 0
    for folder, pats in PLAN:
        seen = set()
        for pat in pats:
            full = pat if pat.startswith('/') else f'{OO}/{pat}'
            for src in sorted(glob.glob(full, recursive=True)):
                if not os.path.isfile(src) or src in seen:
                    continue
                seen.add(src)
                size = os.path.getsize(src)
                if size > MAX_FILE:
                    refused.append((src, f'size {size}'))
                    continue
                if not src.endswith(('.png', '.pdf', '.jpg')):
                    with open(src, 'rb') as f:
                        if SECRET.search(f.read()):
                            refused.append((src, 'secret-like pattern'))
                            continue
                rel = os.path.relpath(src, OO) if src.startswith(OO + '/') else os.path.basename(src)
                out = f'{dest}/{folder}/{rel}'
                if not a.dry:
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    shutil.copy2(src, out)
                rows.append((f'{folder}/{rel}', size, md5(src), src))
                total += size
    if not a.dry:
        with open(f'{dest}/MANIFEST.tsv', 'w') as f:
            f.write('path\tbytes\tmd5\tsource\n')
            for r in rows:
                f.write('\t'.join(map(str, r)) + '\n')
        with open(f'{dest}/README.md', 'w') as f:
            f.write(f'# Beyond the Sight (rfr / oov2) export {a.stamp}\n\n'
                    'paper/: the 8-page paper (PDF, LaTeX, markdown source) and figures.\n'
                    'long_version/: the long report with every detail and its source; appendices A, B/C/E; rule files.\n'
                    'tables/: every number in the paper traces to a CSV here (the text names the file).\n'
                    'decisions/: verdicts and the rules written before each test; the variant log.\n'
                    'scores/: per-pin and per-recording score files behind the tables.\n'
                    'audits/: blind-audit panels, labels and keys. code/: scoring, figure and job scripts.\n'
                    'test_plan/: the sealed-TEST plan and scripts. operations/: STATE, ledger, daily reports, paper log.\n'
                    'Not included: GS Physics data (CC BY-NC 4.0, from the dataset authors), generated clips, samples,\n'
                    'model weights. Dev-set results are exploratory; see decisions/ for each verdict.\n'
                    'MANIFEST.tsv lists every file with its size, md5 and source path.\n')
    print(f'{len(rows)} files, {total / 1e6:.1f} MB -> {dest}{" (dry run)" if a.dry else ""}')
    for src, why in refused:
        print('REFUSED', why, src)


if __name__ == '__main__':
    main()
