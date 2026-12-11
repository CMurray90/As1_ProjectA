"""Fig. 4: session-level convergence (semantic distance) and language style matching by track.
Usage: python 07_sessions_figure.py <out_dir>   (reads session_trajectories_data.csv)"""
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import figstyle as fs

OUT = sys.argv[1]
fs.apply()
d = pd.read_csv(f'{OUT}/session_trajectories_data.csv').dropna(subset=['distance'])
emb = d.embedder.iloc[0]
ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 10]
XP = {s: i for i, s in enumerate(ORDER)}
TICK = ['1', '2', '3', '4', '5', '6', '7', '8', 'Final']
P = [('distance', 'Semantic distance to group', 'Cosine distance (lower = closer)'),
     ('lsm', 'Language style matching', 'LSM with group (higher = more matched)')]

fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
fig.subplots_adjust(wspace=0.38)
for i, (ax, (y, title, ylab)) in enumerate(zip(axs, P)):
    for t, off in (('A', -0.1), ('B', 0.1)):
        s = d[d.Track == t].groupby('sess')[y].agg(['mean', 'std', 'count']).reindex(ORDER).dropna()
        err = s['std'] / np.sqrt(s['count'])   # SEM
        ax.errorbar([XP[k] + off for k in s.index], s['mean'], yerr=err, **dict(fs.TRACK[t], ms=8))
    ax.set_xticks(range(len(ORDER)), TICK)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_xlabel('Session'); ax.set_ylabel(ylab); ax.set_title(title)
    fs.panel_label(ax, 'AB'[i] + '.')
fs.fig_label(fig, 'Fig. 4', y=1.13)
fs.legend_below(fig, axs[0], ncol=2, y=-0.04)
fs.save(fig, f'{OUT}/fig4_session_convergence_{emb}')
print('saved', f'fig4_session_convergence_{emb} (.png, .pdf)')
