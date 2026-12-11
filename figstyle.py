"""Shared figure style for Project A: grayscale, Arial, Excel-like journal look.

Use in any figure script:
    import figstyle as fs
    fs.apply()
    fig, axs = plt.subplots(...)
    fs.fig_label(fig, 'Fig. 3'); fs.panel_label(ax, 'A.')
    ax.errorbar(x, y, yerr=ci, **fs.TRACK['A'])
    fs.legend_below(fig, axs[0], ncol=2)
    fs.save(fig, path)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Four grayscale fills, light to dark, each with a black outline (as in Excel)
WHITE, LIGHT, MID, BLACK = 'white', '#d9d9d9', '#808080', 'black'
FILLS = [WHITE, LIGHT, MID, BLACK]
MARKERS = ['o', 'D', '^', 's']

# Track encoding: marker shape AND fill differ, so it never depends on color
_LINE = dict(color='black', lw=1.0, clip_on=False, mec='black', mew=1.0, ms=9,
             elinewidth=1.0, ecolor='black', capsize=3, capthick=1.0)
TRACK = {
    'A': dict(_LINE, marker='s', mfc=BLACK, label='Track A (gap feedback)', zorder=3),
    'B': dict(_LINE, marker='o', mfc=WHITE, label='Track B (sham)', zorder=4),
}
BAR = dict(color=LIGHT, edgecolor='black', linewidth=1.0)


def font_family():
    names = {f.name for f in font_manager.fontManager.ttflist}
    # Liberation Sans is metrically identical to Arial (same widths); used only where Arial is absent
    return next((f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in names), 'sans-serif')


def apply(base=11):
    plt.rcParams.update({
        'font.family': font_family(), 'font.size': base,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'axes.edgecolor': 'black', 'axes.linewidth': 1.0,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'axes.facecolor': 'white', 'figure.facecolor': 'white',
        'axes.titlesize': base + 1, 'axes.titleweight': 'bold', 'axes.titlepad': 14,
        'axes.labelsize': base + 1, 'axes.prop_cycle': matplotlib.cycler(color=['black']),
        'xtick.color': 'black', 'ytick.color': 'black',
        'xtick.labelsize': base, 'ytick.labelsize': base,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 5, 'ytick.major.size': 5,
        'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
        'legend.frameon': False, 'legend.fontsize': base, 'legend.handlelength': 2.2,
        'lines.color': 'black', 'patch.edgecolor': 'black',
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',  # editable text in vector files
    })


def fig_label(fig, text, x=0.01, y=1.0):
    """'Fig. 3' in bold at the top-left of the figure."""
    fig.text(x, y, text, fontsize=plt.rcParams['font.size'] + 9, fontweight='bold',
             ha='left', va='bottom')


def panel_label(ax, text, x=-0.16, y=1.16):
    """'A.' in bold above the panel's top-left corner."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=plt.rcParams['font.size'] + 9,
            fontweight='bold', ha='left', va='bottom')


def legend_below(target, ax=None, ncol=2, y=-0.02, **kw):
    """Frameless legend centered under a figure (target=fig) or one panel (target=ax)."""
    ax = ax or target
    h, l = ax.get_legend_handles_labels()
    h = [x.lines[0] if hasattr(x, 'lines') else x for x in h]   # marker+line key, no error-bar caps
    if hasattr(target, 'legend') and target is not ax:
        return target.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol,
                             columnspacing=2.5, **kw)
    return ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=ncol,
                     columnspacing=2.5, **kw)


def save(fig, path_no_ext, formats=('png', 'pdf')):
    """Save a 300-dpi PNG for review plus a vector PDF for the journal."""
    for f in formats:
        fig.savefig(f'{path_no_ext}.{f}')
    plt.close(fig)
