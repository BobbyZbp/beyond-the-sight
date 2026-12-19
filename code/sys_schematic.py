"""Schematic state renderer (decision.md C7; card cards/E_builder_schematic.md; methods/schematic_renderer.md). CPU only.

A state picture = every object drawn as a solid shape (bowling pin = surface of revolution, ball = sphere, box for cube_stacks) at
its pose, projected with the camera's K and w2c (OpenCV pinhole, x_cam = w2c @ x_world), filled with the object's mean colour
measured inside its segmentation mask in the first look frame (fallback: fixed palette by object index), Lambert shading plus the
top third of a pin lighter, painter's algorithm (objects far first, faces far first, back faces culled), on black, 640x480.

Pose convention (converted files; harness.py): quaternion (x, y, z, w) is the rotation SINCE THE FIRST ANNOTATED FRAME (identity
there) and position is the object's Gaussian centroid; a point of the first-frame object x0 moves to R_f (x0 - c0) + p_f. In the
first annotated frame every pin stands upright along world UP = -z (the cameras sit at z ~ -0.65 m above the table at z ~ 0), so a
pin's axis at frame f is R_f @ UP. Only poses and sizes enter; the shape template (pin height, belly radius, profile, centroid
height, ball radius) is one constant per class, calibrated (mode `calib`) on 10 dev recordings that are NOT in the acceptance set
(the per-object size_m of the converted files is too noisy: identical pins 0.036 .. 0.063 m wide).

    python sys_schematic.py iou                      acceptance -> tables/schematic_iou.csv, sys/states/check_sheet.png
    python sys_schematic.py calib                    template sweep on the calibration recordings (prints, writes nothing else)
    python sys_schematic.py gt [--root R]            GT pictures, 177 TRAIN recordings x 4 cameras x every annotated frame
    python sys_schematic.py samples --belief-dir D --row NAME [--root R]
Library: draw(objs, K, w2c, ...) -> uint8 (480, 640, 3); objects_for(meta, pos, quat, colours) builds objs.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
CONV = B + '/deps/gs_physics/converted'
RAW = B + '/data/gs_physics/raw_extracted/dataset'
FOLDS = B + '/data/gs_physics/roles/folds_by_layout_177_minimal.json'
READOUT = OO + '/T3/readout_real.json'
H_IMG, W_IMG = 480, 640
UP = np.array([0.0, 0.0, -1.0])
PROCS = 8

# shape template (calibrated by `calib`; see methods/schematic_renderer.md)
TEMPLATE = dict(pin_h=0.140, pin_r=0.021, pin_c=0.46, ball_r=0.0267)
# pin profile: (fraction of height from the base, radius / belly radius), toy pin seen in the frames
PIN_PROFILE = [(0.00, 0.70), (0.05, 0.85), (0.15, 0.97), (0.28, 1.00), (0.40, 0.95), (0.52, 0.80), (0.62, 0.58),
               (0.70, 0.48), (0.76, 0.52), (0.84, 0.60), (0.92, 0.52), (0.97, 0.33), (1.00, 0.00)]
PALETTE = [(230, 60, 60), (60, 160, 230), (240, 200, 40), (80, 200, 90), (200, 90, 220), (250, 140, 40), (40, 210, 200),
           (240, 110, 170), (150, 110, 70), (120, 120, 250), (180, 230, 90), (220, 220, 220)]
NSEG = 20


def quat_to_R(q):
    """harness.py quat_to_R, (x, y, z, w)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def _frame_from_axis(a):
    a = a / np.linalg.norm(a)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return np.stack([u, v, a], axis=1)            # columns: u, v, axis


# ---------------------------------------------------------------- meshes (local frame: axis = +z)
def _revolve(profile_zr, nseg=NSEG, top_part=None):
    """quads of a surface of revolution; profile [(z, r)], z increasing. Returns V (N, 3), faces list of (idx tuple, part)."""
    ang = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    V, F = [], []
    for z, r in profile_zr:
        for a in ang:
            V.append((r * np.cos(a), r * np.sin(a), z))
    n = len(profile_zr)
    for i in range(n - 1):
        part = 1 if (top_part is not None and 0.5 * (profile_zr[i][0] + profile_zr[i + 1][0]) > top_part) else 0
        for j in range(nseg):
            j2 = (j + 1) % nseg
            F.append(((i * nseg + j, i * nseg + j2, (i + 1) * nseg + j2, (i + 1) * nseg + j), part))
    if profile_zr[0][1] > 0:                       # bottom cap (outward normal -z: reverse order)
        F.append((tuple(range(nseg))[::-1], 0))
    if profile_zr[-1][1] > 0:
        F.append((tuple((n - 1) * nseg + j for j in range(nseg)), 1 if top_part is not None else 0))
    return np.array(V), F


def pin_mesh(h, r, c):
    """pin with base at -c*h and top at (1-c)*h along +z (origin = the Gaussian centroid)."""
    prof = [(f * h - c * h, k * r) for f, k in PIN_PROFILE]
    return _revolve(prof, top_part=(2.0 / 3.0 - c) * h)


def ball_mesh(r, nlat=10):
    th = np.linspace(0, np.pi, nlat + 1)
    prof = [(-r * np.cos(t), max(r * np.sin(t), 0.0)) for t in th]
    return _revolve(prof)


def box_mesh(sx, sy, sz):
    """cube_stacks: axis-aligned box of the dataset extents in the first frame (origin = centre)."""
    x, y, z = sx / 2, sy / 2, sz / 2
    V = np.array([(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)])
    F = [((0, 3, 2, 1), 0), ((4, 5, 6, 7), 1), ((0, 1, 5, 4), 0), ((2, 3, 7, 6), 0), ((1, 2, 6, 5), 0), ((0, 4, 7, 3), 0)]
    return V, F


_MESH_CACHE = {}


def mesh_for(kind, dims):
    key = (kind, tuple(np.round(dims, 6)))
    if key not in _MESH_CACHE:
        if kind == 'pin':
            _MESH_CACHE[key] = pin_mesh(*dims)
        elif kind == 'ball':
            _MESH_CACHE[key] = ball_mesh(dims[0])
        else:
            _MESH_CACHE[key] = box_mesh(*dims)
    return _MESH_CACHE[key]


# ---------------------------------------------------------------- scene objects
def kinds(meta):
    """bowling: the mover object is the ball, every other object a pin (object 1 is the 10th pin, typed 'other' by the
    converter's size rule; some pins are typed 'unknown' / 'ball'); cube_stacks: boxes."""
    out = []
    for o in meta['objects']:
        if meta.get('scenario') == 'cube_stacks':
            out.append('box')
        elif o['id'] == meta.get('mover_object'):
            out.append('ball')
        else:
            out.append('pin')
    return out


def objects_for(meta, pos, quat, colours, tmpl=None, up=None):
    """pos (K, 3), quat (K, 4) xyzw relative to the first annotated frame; NaN rows are left out."""
    t = dict(TEMPLATE, **(tmpl or {}))
    R0pin = _frame_from_axis(UP if up is None else np.asarray(up, float))
    objs = []
    for k, (o, kind) in enumerate(zip(meta['objects'], kinds(meta))):
        p, q = pos[k], quat[k]
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
            continue
        R = quat_to_R(np.asarray(q, float))
        if kind == 'pin':
            dims, Rl = (t['pin_h'], t['pin_r'], t['pin_c']), R @ R0pin
        elif kind == 'ball':
            dims, Rl = (t['ball_r'],), R
        else:
            dims, Rl = tuple(o['size_m']), R
        objs.append(dict(id=o['id'], index=k, kind=kind, dims=dims, R=Rl, p=np.asarray(p, float), colour=colours[k]))
    return objs


SS = 4                                                         # supersampling factor (PIL fills polygons inclusively, whole pixels)


def draw(objs, K, w2c, h=H_IMG, w=W_IMG, ids=False, ss=SS):
    """objs from objects_for -> uint8 (h, w, 3) [and int32 id map, 0 = background, else object id: the object covering
    > half of the pixel's ss x ss sub-samples]. Pixel centres at integer (u, v) (OpenCV); drawn at ss x and area-averaged."""
    img = Image.new('RGB', (w * ss, h * ss), (0, 0, 0))
    dr = ImageDraw.Draw(img)
    if ids:
        idm = Image.new('I', (w * ss, h * ss), 0)
        di = ImageDraw.Draw(idm)
    Rw, tw = w2c[:3, :3], w2c[:3, 3]
    cam_c = -Rw.T @ tw
    items = []
    for o in objs:
        V, F = mesh_for(o['kind'], o['dims'])
        Xw = V @ o['R'].T + o['p']
        Xc = Xw @ Rw.T + tw
        items.append((float(np.linalg.norm(o['p'] - cam_c)), o, Xw, Xc, F))
    items.sort(key=lambda x: -x[0])                           # far first
    for dist, o, Xw, Xc, F in items:
        if np.any(Xc[:, 2] <= 1e-3):
            continue
        uv = ss * ((Xc @ K.T)[:, :2] / Xc[:, 2:3] + 0.5) - 0.5
        base = np.array(o['colour'], float)
        faces = []
        for idx, part in F:
            P = Xw[list(idx)]
            nrm = np.cross(P[1] - P[0], P[2] - P[0])
            if np.linalg.norm(nrm) < 1e-12:
                nrm = np.cross(P[2] - P[0], P[3 % len(P)] - P[0])
            ctr = P.mean(0)
            view = cam_c - ctr
            if nrm @ view <= 0:                               # back face
                continue
            nn = nrm / (np.linalg.norm(nrm) + 1e-12)
            lam = 0.45 + 0.55 * max(0.0, float(nn @ (view / np.linalg.norm(view))))
            col = base * lam * (1.35 if part == 1 else 1.0) + (25 if part == 1 else 0)
            faces.append((float(np.linalg.norm(view)), idx, tuple(int(c) for c in np.clip(col, 0, 255))))
        faces.sort(key=lambda x: -x[0])
        for _, idx, col in faces:
            poly = [tuple(uv[i]) for i in idx]
            dr.polygon(poly, fill=col)
            if ids:
                di.polygon(poly, fill=int(o['id']))
    a = np.asarray(img, dtype=np.float32).reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    a = np.clip(np.round(a), 0, 255).astype(np.uint8)
    if not ids:
        return a
    I = np.asarray(idm, dtype=np.int32).reshape(h, ss, w, ss)
    out = np.zeros((h, w), np.int32)
    for i in np.unique(I):
        if i:
            out[(I == i).mean(axis=(1, 3)) > 0.5] = i
    return a, out


# ---------------------------------------------------------------- data access
def scene_files(scene):
    p = CONV + '/' + scene
    meta = json.load(open(p + '.json'))
    z = np.load(p + '.npz')
    return meta, {k: z[k] for k in z.files}


def train_scenes():
    f = json.load(open(FOLDS))['fold']
    s = sorted(f)
    assert len(s) == 177 and all('/train/' in x for x in s)
    return s


def readout_frames():
    return json.load(open(READOUT))['frames']


def mask_path(scene, cam, frame):
    sc = scene.split('/')
    return '%s/%s/%s/%s/filtered_segmentation_DAM4SAM/%05d.png' % (RAW, sc[0], sc[-1], cam, frame)


def rgb_path(scene, cam, frame):
    sc = scene.split('/')
    return '%s/%s/%s/%s/rgb/%05d.jpg' % (RAW, sc[0], sc[-1], cam, frame)


def key_rgb(o):
    return np.round(np.array([float(x) for x in o['colour_key'].split('_')]) * 255).astype(int)


def first_look_frame(scene, meta, rf=None):
    """dev recordings: t_turn - 2 (harness: the growing look t_turn - 2 ... t_turn + k), clipped into the annotated range;
    other TRAIN recordings: the first annotated frame."""
    f0 = meta['frames'][0]
    if rf is not None and scene in rf:
        return max(f0, min(int(rf[scene]['t_turn']) - 2, meta['frames'][-1]))
    return f0


def colours_for(scene, meta, cam, frame):
    """mean RGB inside each object's mask in `frame` of camera `cam`; fallback palette by object index (< 20 pixels)."""
    try:
        mk = np.asarray(Image.open(mask_path(scene, cam, frame)).convert('RGB'))
        im = np.asarray(Image.open(rgb_path(scene, cam, frame)).convert('RGB'))
    except FileNotFoundError:
        mk = im = None
    out, src = [], []
    for k, o in enumerate(meta['objects']):
        sel = np.all(mk == key_rgb(o), axis=2) if mk is not None else None
        if sel is not None and sel.sum() >= 20:
            out.append(tuple(int(v) for v in im[sel].mean(0))); src.append('mask')
        else:
            out.append(PALETTE[k % len(PALETTE)]); src.append('palette')
    return out, src


def gt_pose(z, fi):
    """pose of every object at annotated index fi; an invalid (object, frame) takes the nearest valid frame, earlier first."""
    pos, quat = z['position'][fi].copy(), z['quaternion'][fi].copy()
    nfill = 0
    for k in range(pos.shape[0]):
        if z['valid'][fi, k]:
            continue
        ok = np.where(z['valid'][:, k])[0]
        if len(ok) == 0:
            pos[k] = np.nan; quat[k] = np.nan; continue
        e = ok[ok <= fi]
        j = e[-1] if len(e) else ok[0]
        pos[k], quat[k] = z['position'][j, k], z['quaternion'][j, k]
        nfill += 1
    return pos, quat, nfill


def atomic_png(arr, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.tmp%d.png' % (path.stem, os.getpid()))
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- IoU (acceptance)
def iou_one(args):
    scene, cam, frames, tmpl = args
    meta, z = scene_files(scene)
    ci = meta['cameras']['cam_id'].index(cam)
    rf = readout_frames()
    cols, _ = colours_for(scene, meta, cam, first_look_frame(scene, meta, rf))
    rows, pics = [], {}
    for tag, fr in frames:
        fi = meta['frames'].index(fr)
        pos, quat, _ = gt_pose(z, fi)
        objs = objects_for(meta, pos, quat, cols, tmpl)
        img, idm = draw(objs, z['K'][ci], z['w2c'][ci], ids=True)
        mk = np.asarray(Image.open(mask_path(scene, cam, fr)).convert('RGB'))
        for k, (o, kind) in enumerate(zip(meta['objects'], kinds(meta))):
            m = np.all(mk == key_rgb(o), axis=2)
            d = idm == o['id']
            if m.sum() == 0:
                rows.append((scene, tag, fr, o['id'], kind, o['type'], int(z['valid'][fi, k]), 0, int(d.sum()), ''))
                continue
            iou = (m & d).sum() / float((m | d).sum())
            rows.append((scene, tag, fr, o['id'], kind, o['type'], int(z['valid'][fi, k]), int(m.sum()), int(d.sum()),
                         '%.4f' % iou))
        pics[tag] = (img, mk)
    return rows, pics


def acceptance_sets():
    rf = readout_frames()
    dev = sorted(rf)
    return dev[:20], dev[-10:], rf


def jobs_for(scenes, rf, tmpl=None, cams=None):
    jobs = []
    for s in scenes:
        meta, _ = scene_files(s)
        fr = [('first_look', first_look_frame(s, meta, rf)), ('t_turn', int(rf[s]['t_turn'])), ('t_return', int(rf[s]['t_return']))]
        for cam in (cams or [rf[s]['camera']]):
            jobs.append((s, cam, fr, tmpl))
    return jobs


def summarize(rows, label=''):
    v = [r for r in rows if r[-1] != '']
    a = np.array([float(r[-1]) for r in v])
    out = {'n': len(a), 'mean': float(a.mean()) if len(a) else float('nan')}
    for kind in ('pin', 'ball'):
        b = np.array([float(r[-1]) for r in v if r[4] == kind])
        out[kind] = (len(b), float(b.mean()) if len(b) else float('nan'))
    b = np.array([float(r[-1]) for r in v if r[5] == 'other'])
    out['obj1_other'] = (len(b), float(b.mean()) if len(b) else float('nan'))
    return out


def cmd_calib(a):
    _, cal, rf = acceptance_sets()
    meta, _ = scene_files(cal[0])
    if a.grid:
        grid = json.loads(a.grid)
    else:
        grid = [dict(pin_h=h, pin_r=r, pin_c=c) for h in (0.13, 0.135, 0.14) for r in (0.020, 0.022, 0.024) for c in (0.44, 0.50)]
    with Pool(PROCS) as pool:
        for g in grid:
            res = pool.map(iou_one, jobs_for(cal, rf, g, cams=meta['cameras']['cam_id']))
            rows = [r for rr, _ in res for r in rr]
            sm = summarize(rows)
            sm['by_frame'] = {t: summarize([r for r in rows if r[1] == t])['mean'] for t in ('first_look', 't_turn', 't_return')}
            print(json.dumps(g), json.dumps(sm), flush=True)


def cmd_iou(a):
    acc, cal, rf = acceptance_sets()
    assert not set(acc) & set(cal)
    t0 = time.time()
    with Pool(PROCS) as pool:
        res = pool.map(iou_one, jobs_for(acc, rf))
    dt = time.time() - t0
    rows = [r for rr, _ in res for r in rr]
    out = Path(a.csv)
    assert not out.exists() or a.force, '%s exists (never overwrite)' % out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        f.write('scene,frame,frame_index,object,kind,converted_type,valid,mask_px,drawn_px,iou\n')
        for r in rows:
            f.write(','.join(str(x) for x in r) + '\n')
    s = summarize(rows)
    print(json.dumps(dict(s, seconds=round(dt, 1), recordings=len(acc), template=TEMPLATE)))
    print('frames:', {t: summarize([r for r in rows if r[1] == t])['mean'] for t in ('first_look', 't_turn', 't_return')})
    print('rows without a mask:', sum(1 for r in rows if r[-1] == ''))
    # contact sheet: 6 recordings x (real | schematic | overlay) at t_return
    sheet = Image.new('RGB', (3 * 320, 6 * 240))
    for i, (job, (_, pics)) in enumerate(list(zip(jobs_for(acc, rf), res))[:6]):
        s_, cam, fr, _ = job
        img, mk = pics['t_return']
        real = np.asarray(Image.open(rgb_path(s_, cam, dict(fr)['t_return'])).convert('RGB'))
        ov = real.copy()
        dm = img.sum(2) > 0
        ov[dm] = (0.45 * real[dm] + 0.55 * img[dm]).astype(np.uint8)
        edge = (mk.sum(2) > 0) & ~np.roll(mk.sum(2) > 0, 1, axis=0) | (mk.sum(2) > 0) & ~np.roll(mk.sum(2) > 0, 1, axis=1)
        ov[edge] = (255, 255, 255)
        for j, x in enumerate((real, img, ov)):
            sheet.paste(Image.fromarray(x).resize((320, 240)), (j * 320, i * 240))
        ImageDraw.Draw(sheet).text((4, i * 240 + 4), '%s t_return=%d' % (s_.split('/')[-1], dict(fr)['t_return']), fill=(255, 255, 0))
    Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
    assert not Path(a.sheet).exists() or a.force
    sheet.save(a.sheet)


# ---------------------------------------------------------------- gt and samples
def gt_one(args):
    scene, cam, root = args
    meta, z = scene_files(scene)
    ci = meta['cameras']['cam_id'].index(cam)
    rf = readout_frames()
    cols, src = colours_for(scene, meta, cam, first_look_frame(scene, meta, rf))
    d = Path(root) / scene.replace('/', '__') / cam
    nw = nskip = nfill = 0
    t0 = time.time()
    for fi, fr in enumerate(meta['frames']):
        p = d / ('%05d.png' % fr)
        if p.exists():
            nskip += 1; continue
        pos, quat, nf = gt_pose(z, fi)
        nfill += nf
        atomic_png(draw(objects_for(meta, pos, quat, cols), z['K'][ci], z['w2c'][ci]), p)
        nw += 1
    return dict(scene=scene, cam=cam, written=nw, existing=nskip, filled=nfill, palette=src.count('palette'),
                frames=[meta['frames'][0], meta['frames'][-1]], seconds=time.time() - t0)


def cmd_gt(a):
    scenes = train_scenes()
    jobs = []
    for s in scenes:
        meta, _ = scene_files(s)
        sc = s.split('/')
        cams = sorted(x.name for x in Path(RAW, sc[0], sc[-1]).iterdir() if (x / 'rgb').is_dir())
        assert cams == sorted(meta['cameras']['cam_id']), s
        for cam in cams:
            jobs.append((s, cam, a.root))
    t0 = time.time()
    log = Path(a.root) / '_gt_log.jsonl'
    log.parent.mkdir(parents=True, exist_ok=True)
    tot = dict(written=0, existing=0, filled=0, palette=0)
    with Pool(PROCS) as pool, open(log, 'a') as lf:
        for r in pool.imap_unordered(gt_one, jobs):
            lf.write(json.dumps(r) + '\n'); lf.flush()
            for k in tot:
                tot[k] += r[k]
    print(json.dumps(dict(tot, jobs=len(jobs), scenes=len(scenes), seconds=round(time.time() - t0, 1))))


def samples_one(args):
    path, item, root, row, point = args
    scene = item.split('__L')[0].replace('__', '/')
    assert '/train/' in scene
    rf = readout_frames()[scene]
    cam, t_ret, t_turn = rf['camera'], int(rf['t_return']), int(rf['t_turn'])
    meta, z = scene_files(scene)
    ci = meta['cameras']['cam_id'].index(cam)
    cols, _ = colours_for(scene, meta, cam, first_look_frame(scene, meta, {scene: rf}))
    S = np.load(path)
    P, Q = S['position'], S['quaternion']
    look_end = t_turn + point                                    # growing look t_turn - 2 ... t_turn + k
    li = meta['frames'].index(min(look_end, meta['frames'][-1]))
    nn = nw = 0
    for s in range(P.shape[0]):
        pos, quat = P[s].copy(), Q[s].copy()
        for k in range(pos.shape[0]):
            if not (np.all(np.isfinite(pos[k])) and np.all(np.isfinite(quat[k]))):
                ok = np.where(z['valid'][:li + 1, k])[0]           # last seen pose (<= look end), never a later frame
                if len(ok):
                    if not np.all(np.isfinite(pos[k])):
                        pos[k] = z['position'][ok[-1], k]
                    if not np.all(np.isfinite(quat[k])):
                        quat[k] = z['quaternion'][ok[-1], k]
                nn += 1
        out = Path(root) / row / ('p%d' % point) / ('s%d' % s) / scene.replace('/', '__') / cam / ('%05d.png' % t_ret)
        if out.exists():
            continue
        atomic_png(draw(objects_for(meta, pos, quat, cols), z['K'][ci], z['w2c'][ci]), out)
        nw += 1
    return item, nw, nn


def cmd_samples(a):
    t0 = time.time()
    jobs = []
    for pd in sorted(Path(a.belief_dir).iterdir()):
        if not (pd.is_dir() and pd.name.startswith('p')):
            continue
        point = int(pd.name[1:])
        for f in sorted(pd.glob('*_K4.npz')):
            item = f.name[:-len('_K4.npz')]
            jobs.append((str(f), item, a.root, a.row, point))
    with Pool(PROCS) as pool:
        res = pool.map(samples_one, jobs)
    print(json.dumps(dict(row=a.row, belief_dir=a.belief_dir, items=len(res), written=sum(r[1] for r in res),
                          nan_object_samples_filled=sum(r[2] for r in res), seconds=round(time.time() - t0, 1))))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('iou'); p.add_argument('--csv', default=OO + '/tables/schematic_iou.csv')
    p.add_argument('--sheet', default=OO + '/sys/states/check_sheet.png'); p.add_argument('--force', action='store_true')
    p = sp.add_parser('calib'); p.add_argument('--grid', default='')
    p = sp.add_parser('gt'); p.add_argument('--root', default=OO + '/sys/states/GT')
    p = sp.add_parser('samples'); p.add_argument('--belief-dir', required=True); p.add_argument('--row', required=True)
    p.add_argument('--root', default=OO + '/sys/states')
    a = ap.parse_args()
    dict(iou=cmd_iou, calib=cmd_calib, gt=cmd_gt, samples=cmd_samples)[a.cmd](a)


if __name__ == '__main__':
    main()
