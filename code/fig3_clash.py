"""Collision check for the fig3 figures (card FIG3-COVCUBE, Dec 18). New file.

check(fig, texts, lines, markers, polys) draws the figure, then reports every pair that touches:
  text vs text (window boxes), text vs sampled points of the given lines, text vs marker discs, text vs given polygons.
Returns a list of strings; empty = nothing touches.
"""
import numpy as np


def _bbox(t, r, pad):
    b = t.get_window_extent(renderer=r)
    return np.array([b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad])


def _inside(pts, b):
    return (pts[:, 0] > b[0]) & (pts[:, 0] < b[2]) & (pts[:, 1] > b[1]) & (pts[:, 1] < b[3])


def check(fig, texts, lines=(), markers=(), polys=(), pad_pt=0.8):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    pad = pad_pt * px
    named = [(n, t) for n, t in texts if t.get_visible() and t.get_text().strip()]
    boxes = [(n, _bbox(t, r, pad)) for n, t in named]
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                out.append('text %r touches text %r' % (boxes[i][0], boxes[j][0]))
    for ln_name, ln in lines:
        xy = ln.get_transform().transform(np.column_stack(ln.get_data()).astype(float))
        seg = []
        for k in range(len(xy) - 1):
            s = np.linspace(0, 1, 60)[:, None]
            seg.append(xy[k] * (1 - s) + xy[k + 1] * s)
        pts = np.vstack(seg) if seg else xy
        hw = ln.get_linewidth() * px / 2
        for n, b in boxes:
            bb = b + np.array([-hw, -hw, hw, hw])
            if _inside(pts, bb).any():
                out.append('text %r touches line %r' % (n, ln_name))
    for m_name, ln in markers:
        xy = ln.get_transform().transform(np.column_stack(ln.get_data()).astype(float))
        rad = ln.get_markersize() * px / 2 + ln.get_markeredgewidth() * px / 2
        for n, b in boxes:
            cx = np.clip(xy[:, 0], b[0], b[2])
            cy = np.clip(xy[:, 1], b[1], b[3])
            if (np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < rad).any():
                out.append('text %r touches marker %r' % (n, m_name))
    for p_name, pc in polys:
        for path in pc.get_paths():
            v = pc.get_transform().transform(path.vertices)
            pth = type(path)(v)
            for n, b in boxes:
                gx, gy = np.meshgrid(np.linspace(b[0], b[2], 12), np.linspace(b[1], b[3], 6))
                if pth.contains_points(np.column_stack([gx.ravel(), gy.ravel()])).any():
                    out.append('text %r touches area %r' % (n, p_name))
    return out
