"""CB1 launcher for the cube video workers: the bowling workers (code/e3_curve.py, code/sys_infer.py; both unchanged) run inside a
process that first installs cb1_lib (tripwire on 'SEALED' / oov2/TEST paths; gs_cache.Seq -> DevSeq, which checks
oov2/cube/split_dev.txt only). Without it every cube clip would call gs_cache.Seq, which opens oov2/cube/split_test_SEALED.txt.

sys_infer.generate_clip passes the module constant E.PROMPT (the BOWLING prompt) to the pipeline; e3_curve passes the unit's
"prompt". For the same behaviour on cubes, mode `sys` sets E.PROMPT to the unit's "prompt" field for the duration of each clip
(meta.json then records the prompt actually used); a unit without "prompt" keeps E.PROMPT unchanged.

    python cb1_worker.py e3  worker --root RUN --out RUN/clips --tag TAG [--dry] [--hard-end EPOCH] ...   (= e3_curve.py worker)
    python cb1_worker.py e3  requeue --root RUN
    python cb1_worker.py sys worker --root RUN --out RUN/clips --tag TAG [--dry] [--hard-end EPOCH] ...   (= sys_infer.py worker)
    python cb1_worker.py sys requeue --root RUN
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cb1_lib as L  # noqa: E402

L.install()


def main():
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == 'e3':
        import e3_curve as C
        sys.argv = ['e3_curve.py'] + rest
        C.main()
    elif mode == 'sys':
        import sys_infer as SI
        orig = SI.generate_clip

        def generate_clip(pipe, dev, spec, out_dir, dry):
            old = SI.E.PROMPT
            SI.E.PROMPT = spec.get('prompt', old)
            try:
                return orig(pipe, dev, spec, out_dir, dry)
            finally:
                SI.E.PROMPT = old
        SI.generate_clip = generate_clip
        sys.argv = ['sys_infer.py'] + rest
        SI.main()
    else:
        raise SystemExit('mode e3 | sys')


if __name__ == '__main__':
    main()
