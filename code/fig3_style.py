"""Shared style for the redrawn report figures (STORY_1218.md ADDENDUM 5, Dec 18).

Import this module in every fig3_*.py script and call apply(). Do not copy values out of it.
One colour and one marker per method, the same in every figure.
"""
import matplotlib as mpl
from matplotlib import font_manager

# ---- identity of each method (colour, marker) ---------------------------------------------------
C_OURS = '#483e8c'    # our method
C_PHYS = '#1b76d2'    # physics without the selector
C_VIDEO = '#dc8969'   # every video model
C_COPY = '#7a7a7a'    # last-frame copy
C_REAL = '#000000'    # real returned frames
C_GRID = '#d9d9d9'    # faint dashed grid, iso curves
C_NOTE = '#555555'    # secondary notes only (never the darkest item in a figure)
C_FAIL_BG = '#f6ece6'  # light background block behind failure rows
C_AWAY = '#2b2b2b'    # the "camera away" block

M_OURS, M_PHYS, M_VIDEO, M_COPY, M_REAL = 'o', 's', '^', 'D', 'P'

# ---- sizes (printed size; the figures are included at 100 %) ------------------------------------
W_DOUBLE = 6.875      # in, two columns
W_SINGLE = 3.25       # in, one column
FS = 8.0              # default text
FS_MIN = 7.5          # nothing smaller than this
FS_PANEL = 9.0        # panel labels "(a)", "(b)": bold; nothing else is bold
LW_AXIS = 0.6
LW_DATA = 1.2
LW_CI = 1.0
LW_FRAME = 0.5        # thin black border around every photo
MS = 4.5              # marker size, pt
DPI = 300

FONT = 'Liberation Sans'   # metric-compatible with Arial


def apply():
    """Set the rcParams shared by all figures. Fails loudly if the font is missing."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    if FONT not in names:
        raise RuntimeError('font %s not found; do not fall back silently' % FONT)
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [FONT],
        'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
        'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
        'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic',
        'mathtext.bf': FONT + ':bold',
        'text.color': 'black', 'axes.labelcolor': 'black', 'axes.edgecolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'axes.linewidth': LW_AXIS, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.major.width': LW_AXIS, 'ytick.major.width': LW_AXIS,
        'lines.linewidth': LW_DATA, 'lines.markersize': MS,
        'grid.color': C_GRID, 'grid.linewidth': 0.4, 'grid.linestyle': (0, (3, 3)),
        'legend.frameon': False, 'legend.handlelength': 1.4,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': DPI, 'figure.dpi': DPI,
        'savefig.pad_inches': 0.01,
    })


def panel_label(ax_or_fig, text, x, y, **kw):
    """Draw a panel label such as '(a)': bold, FS_PANEL, black. x, y in the object's own coordinates."""
    kw.setdefault('ha', 'left')
    kw.setdefault('va', 'top')
    target = ax_or_fig
    if hasattr(target, 'transAxes'):
        kw.setdefault('transform', target.transAxes)
    return target.text(x, y, text, fontsize=FS_PANEL, fontweight='bold', color='black', **kw)


def frame_border(ax):
    """Thin black border on a photo axes; no ticks."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(LW_FRAME)
        s.set_color('black')


def save(fig, stem):
    """Write <stem>.pdf (vector) and <stem>.png at the figure's exact size (no tight bbox: sizes are part of the spec)."""
    fig.savefig(stem + '.pdf')
    fig.savefig(stem + '.png', dpi=DPI)
