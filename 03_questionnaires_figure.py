"""Fig. 3 (VAS + Knowledge Integration) and Supp. Fig. (TTURC subscales) by track across Sessions 1, 6, 10.
Usage: python 03_questionnaires_figure.py <out_dir>   (reads questionnaires_long.csv)"""
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figstyle as fs

OUT = sys.argv[1]
fs.apply()
d = pd.read_csv(f'{OUT}/questionnaires_long.csv')
X = {1: 0, 6: 1, 10: 2}


def panel(ax, y, title, ylab, lim, ticks):
    for t, off in (('A', -0.07), ('B', 0.07)):
        s = d[d.Track == t].dropna(subset=[y]).groupby('session')[y].agg(['mean', 'std', 'count'])
        err = s['std'] / np.sqrt(s['count'])   # SEM
        ax.errorbar(s.index.map(X) + off, s['mean'], yerr=err, **fs.TRACK[t])
    ax.set_xticks([0, 1, 2], ['Session 1', 'Session 6', 'Session 10'])
    pad = 0.06 * (lim[1] - lim[0])
    ax.set_xlim(-0.4, 2.4); ax.set_ylim(lim[0], lim[1] + pad); ax.set_yticks(ticks)
    ax.spines['left'].set_bounds(*lim)
    ax.set_title(title); ax.set_ylabel(ylab)


def figure(spec, label, fname, width):
    fig, axs = plt.subplots(1, len(spec), figsize=(width, 4.2))
    fig.subplots_adjust(wspace=0.45)
    for i, (ax, args) in enumerate(zip(axs, spec)):
        panel(ax, *args)
        fs.panel_label(ax, 'ABCDE'[i] + '.')
    fs.fig_label(fig, label, y=1.13)
    fs.legend_below(fig, axs[0], ncol=2, y=-0.02)
    fs.save(fig, f'{OUT}/{fname}')


figure([('VAS', 'Shared understanding', 'VAS rating (0–100)', (0, 100), range(0, 101, 25)),
        ('KI', 'Knowledge integration', 'Mean item score (1–5)', (1, 5), range(1, 6))],
       'Fig. 3', 'fig3_questionnaires', 8.5)
figure([('TTURC_collab', 'Satisfaction with\ncollaboration', 'Mean item score (1–5)', (1, 5), range(1, 6)),
        ('TTURC_trust', 'Trust and respect', 'Mean item score (1–5)', (1, 5), range(1, 6)),
        ('TTURC_TDI', 'Transdisciplinary\nintegration', 'Mean item score (1–5)', (1, 5), range(1, 6))],
       'Supp. Fig. S1', 'figS1_tturc', 12)
print('saved fig3_questionnaires and figS1_tturc (.png, .pdf); font:', fs.font_family())
