"""TEST ONLY -- stand-in state renderer for the --dry / smoke tests of sys_train.py and sys_infer.py. NOT a method, NOT for results.

It writes END-STATE stand-in "state pictures" = the REAL camera frame at that index, blurred and desaturated, in the state-picture
layout ROOT/<scene with / -> __>/<camera>/<real frame index %05d>.png (640x480) (decision.md C7: the real pictures are plain
projected renders of the object poses on black; these stand-ins only exercise the code path). Because these are the real (future) frames, they leak the
target: a model trained or evaluated on them measures nothing. ROOT/TEST_ONLY is written; sys_train.py and sys_infer.py refuse such
a root outside --dry unless explicitly told it is a smoke test (--allow-test-states / unit field allow_test_states).

    python sys_fake_states.py --root DIR --scene bowling/train/scene_00032 [--scene ...] [--cams all|CAM,CAM] [--frames all|A:B]
    python sys_fake_states.py --units QUEUE_DIR     (for each unit under QUEUE_DIR/todo with a state_root: its t_return picture,
                                                     written into that unit's own state_root, which gets a TEST_ONLY marker)
Frames that do not exist as real frames (past the recording's end) are not written (so the consumer sees them missing).
TRAIN recordings only (asserted).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

RAW = Path('/pscratch/sd/b/bobby/rfr_b/data/gs_physics/raw_extracted/dataset')


def fake(src):
    im = Image.open(src).convert('RGB').filter(ImageFilter.GaussianBlur(6))
    a = np.asarray(im).astype(np.float32)
    g = a.mean(axis=2, keepdims=True)
    a = 0.3 * a + 0.7 * g                                    # desaturated
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def write(root, scene, cam, idx):
    assert '/train/' in scene, 'TRAIN recordings only'
    d = RAW / scene.split('/')[0] / scene.split('/')[-1] / cam / 'rgb'
    od = Path(root) / scene.replace('/', '__') / cam; od.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in idx:
        src = d / ('%05d.jpg' % i)
        if not src.exists() or (od / ('%05d.png' % i)).exists():
            continue
        fake(src).save(od / ('%05d.png' % i)); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=''); ap.add_argument('--scene', action='append', default=[])
    ap.add_argument('--cams', default='all'); ap.add_argument('--frames', default='all'); ap.add_argument('--units', default='')
    a = ap.parse_args()
    n = 0
    for s in a.scene:
        n += scene_frames(Path(a.root), s, a.cams, a.frames)
    if a.units:
        for f in sorted((Path(a.units) / 'todo').glob('*.json')):
            u = json.loads(f.read_text())
            if u.get('state_root'):
                mark(Path(u['state_root'])); n += write(u['state_root'], u['scene'], u['camera'], [u['t_return']])
    print('TEST ONLY fake state pictures written:', n)


def mark(root):
    if root.exists() and any(root.iterdir()) and not (root / 'TEST_ONLY').exists():
        raise SystemExit('refusing to write stand-ins into a non-empty real state root: %s' % root)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'TEST_ONLY').write_text('TEST ONLY: blurred/desaturated REAL frames written by sys_fake_states.py. Leaks the target. '
                                    'Never use for training or results.\n')


def scene_frames(root, s, cams_arg, frames_arg):
    mark(root); n = 0
    if True:
        d = RAW / s.split('/')[0] / s.split('/')[-1]
        cams = sorted(x.name for x in d.iterdir() if (x / 'rgb').is_dir()) if cams_arg == 'all' else cams_arg.split(',')
        for c in cams:
            nf = len(list((d / c / 'rgb').glob('*.jpg')))
            lo, hi = (0, nf) if frames_arg == 'all' else map(int, frames_arg.split(':'))
            n += write(root, s, c, range(lo, hi))
    return n


if __name__ == '__main__':
    main()
