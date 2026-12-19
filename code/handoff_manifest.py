#!/usr/bin/env python3
"""Write HANDOFF/MANIFEST_FULL.tsv: path (relative to HANDOFF), size, sha256 and mtime of every file under oov2/ and deps/ and
of the top-level plan files. signals/, results_B/, export/ (B's areas and later bundles) and the manifest itself are not listed.
    python3 handoff_manifest.py [--root /global/cfs/cdirs/m4999/rfr_oov2_handoff]
Login node, single process, read-only on the copy except the manifest it writes (via a .tmp file and rename)."""
import argparse, hashlib, os, time

ap = argparse.ArgumentParser(); ap.add_argument('--root', default='/global/cfs/cdirs/m4999/rfr_oov2_handoff')
R = ap.parse_args().root.rstrip('/')
out = []
for top in ('oov2', 'deps'):
    for d, dirs, files in os.walk(R + '/' + top):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(d, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            out.append(p)
for f in sorted(os.listdir(R)):
    if f.endswith('.md') or f in ('golden_check.py',):
        out.append(R + '/' + f)
t0 = time.time(); n = 0; tot = 0
with open(R + '/MANIFEST_FULL.tsv.tmp', 'w') as fh:
    fh.write('# written %s by session J (code/handoff_manifest.py); sha256 of each file at that time\n' % time.strftime('%F %T %Z'))
    fh.write('path\tsize\tsha256\tmtime\n')
    for p in out:
        h = hashlib.sha256()
        with open(p, 'rb') as g:
            for b in iter(lambda: g.read(1 << 20), b''):
                h.update(b)
        st = os.stat(p)
        fh.write('%s\t%d\t%s\t%s\n' % (os.path.relpath(p, R), st.st_size, h.hexdigest(), time.strftime('%F %T', time.localtime(st.st_mtime))))
        n += 1; tot += st.st_size
os.rename(R + '/MANIFEST_FULL.tsv.tmp', R + '/MANIFEST_FULL.tsv')
os.chmod(R + '/MANIFEST_FULL.tsv', 0o640)
print('manifest: %d files, %.2f GB, %.0f s' % (n, tot / 1e9, time.time() - t0))
