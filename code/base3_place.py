"""Card BL2 (builder): helpers shared by the two BL2 base3 rows (COSMOS2B, LTXV). New file; base3_lib is unchanged.
- look_frames(point, scene): the recording's LOOK frames exactly as the seen item lists them (e3_curve.seen_items: 3 at +0, 5 at +2,
  consecutive real frames ending at look_end). Cached per point.
- place(frame640, H, W) / unplace(frame, H, W): the base VACE row's centred placement (e3_vace_continue.build: camera A centred on a
  grey-128 canvas, aspect kept) generalised to a canvas whose height is not 480: the 640x480 frame is scaled to the canvas height
  (aspect 4:3 kept, width rounded), centred horizontally, grey 128 bands left and right; unplace is the exact inverse geometry
  (centre crop of the placed width, resized back to 640x480). Resizes use PIL bicubic as the other rows.
"""
import functools

import numpy as np
from PIL import Image

import base3_lib as L

GREY = 128


@functools.lru_cache(maxsize=4)
def _seen(point):
    return L.EC.seen_items(point)


def look_frames(point, scene):
    z = np.load(_seen(point)[scene])
    return [int(x) for x in z['frames']]


def geom(H, W):
    """(w, h, x0, y0) of the placed frame: largest 4:3 box inside HxW, centred (real rows: height-filling, bands left/right only)"""
    s = min(H / 480.0, W / 640.0)
    w, h = int(round(640 * s)), int(round(480 * s))
    return w, h, (W - w) // 2, (H - h) // 2


def place(f, H, W):
    w, h, x0, y0 = geom(H, W)
    c = np.full((H, W, 3), GREY, np.uint8)
    c[y0:y0 + h, x0:x0 + w] = np.asarray(Image.fromarray(f).resize((w, h), Image.BICUBIC))
    return c


def unplace(f, H, W):
    w, h, x0, y0 = geom(H, W)
    return np.asarray(Image.fromarray(np.ascontiguousarray(f[y0:y0 + h, x0:x0 + w])).resize((640, 480), Image.BICUBIC))


def rgb(scene, cam, t):
    return np.array(Image.open(L.rgb_path(scene, cam, t)))[..., :3]
