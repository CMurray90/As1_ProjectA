"""Aim 3: gap types flagged by the AI feedback system (Track A emails).

Parses every Track A feedback email into one row per flagged gap (type, quote, explanation),
then summarizes gap types overall, by session and by group, picks example quotes, and draws
the figure.

Usage: python 08_feedback_gaps.py data/feedback_trackA out
Email files keep their Drive names: "<speaker> - Group <g> Session <s> - Track A.txt".
"""
import sys, re, glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

D, OUT = sys.argv[1], sys.argv[2]
key = pd.read_csv(f'{OUT}/speaker_map.csv')          # from 05_sessions_speaker_map.py
TYPES = ['Jargon overload', 'Language gaps', 'Precision imbalance', 'Value-coded language', 'Assumption opacity',
         'Concept bridging', 'Framing asymmetry', 'Narrative gaps', 'Scale mismatch', 'Silent misunderstandings']


def to_pid(g, name):
    k = key[(key.group == g) & (~key.pid.isin(['RES', 'UNK']))]
    hit = k[k.speaker.str.lower() == name.lower()]
    if not len(hit):                                     # spelling variants of a speaker's name
        hit = k[k.speaker.str.lower().str.startswith(name.split()[0].lower().rstrip('e'))]
    return hit.pid.iloc[0] if len(hit) else None


gaps, mails = [], []
for p in sorted(glob.glob(f'{D}/*.txt')):
    fn = os.path.basename(p)
    m = re.match(r'(.+?) - Group (\d) [Ss]ession (\d+) - Track A', fn)
    if not m:
        continue
    name, g, s = m.group(1), int(m.group(2)), int(m.group(3))
    t = open(p, encoding='utf-8-sig').read()
    found = re.findall(r'Gap type:\s*(.+?)\s*\n.*?\nQuote:\s*(.+?)\s*\nWhy flagged:\s*(.+?)\s*(?:\n|$)', t, flags=re.S)
    pid = to_pid(g, name)
    mails.append(dict(group=g, session=s, speaker=name, pid=pid, n_gaps=len(found)))
    for gt, q, why in found:
        gaps.append(dict(group=g, session=s, speaker=name, pid=pid, gap_type=gt.strip(),
                         quote=q.strip().strip('"“”'), why=why.strip()))
G, M = pd.DataFrame(gaps), pd.DataFrame(mails)
assert set(G.gap_type) <= set(TYPES), set(G.gap_type) - set(TYPES)
G.to_csv(f'{OUT}/feedback_gaps.csv', index=False)
M.to_csv(f'{OUT}/feedback_emails.csv', index=False)

# ---- summaries ----
tot = G.gap_type.value_counts().reindex(TYPES).fillna(0).astype(int)
summ = pd.DataFrame({'gaps': tot, 'percent': (100 * tot / tot.sum()).round(1),
                     'participants_flagged': G.groupby('gap_type').pid.nunique().reindex(TYPES).fillna(0).astype(int)})
summ = summ.sort_values('gaps', ascending=False)
summ.to_csv(f'{OUT}/feedback_gap_types.csv')
by_session = pd.crosstab(G.gap_type, G.session).reindex(TYPES).fillna(0).astype(int)
by_session.to_csv(f'{OUT}/feedback_gaps_by_session.csv')
by_group = pd.crosstab(G.gap_type, G.group).reindex(TYPES).fillna(0).astype(int)
by_group.to_csv(f'{OUT}/feedback_gaps_by_group.csv')
# early (Sessions 1-3) vs later (4-7) share of each type
G['phase'] = np.where(G.session <= 3, 'Sessions 1-3', 'Sessions 4-7')
phase = (pd.crosstab(G.gap_type, G.phase, normalize='columns') * 100).round(1).reindex(TYPES)
phase.to_csv(f'{OUT}/feedback_gaps_by_phase.csv')
# how often the same person got the same type again in a later session
rep = G.drop_duplicates(['pid', 'session', 'gap_type']).groupby(['pid', 'gap_type']).session.nunique()
repeat_share = (rep >= 2).mean()
# two example quotes per type (shortest complete quotes, different people where possible)
ex = []
for t in TYPES:
    sub = G[G.gap_type == t].assign(L=lambda x: x.quote.str.len())
    sub = sub[(sub.L >= 40) & (~sub.quote.str.contains(r'\(\d+:\d+\)'))].sort_values('L')
    ex.append(sub.drop_duplicates('pid').head(2)[['gap_type', 'group', 'session', 'quote', 'why']])
pd.concat(ex).to_csv(f'{OUT}/feedback_gap_examples.csv', index=False)

print(f'Emails: {len(M)} (Groups {sorted(M.group.unique())}, Sessions {M.session.min()}-{M.session.max()}); '
      f'gaps: {len(G)}; per email: median {M.n_gaps.median():.0f}, range {M.n_gaps.min()}-{M.n_gaps.max()}; '
      f'participants: {M.pid.nunique()}')
print(summ.to_string())
print('\nShare of (person, type) pairs flagged in 2+ sessions:', round(repeat_share, 2))
print(phase.to_string())

# ---- figure (Fig. 2) ----
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import figstyle as fs
fs.apply()
s = summ.sort_values('gaps')
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(s.index, s.gaps, height=0.6, **fs.BAR)
for i, (n, pc) in enumerate(zip(s.gaps, s.percent)):
    ax.text(n + 1.5, i, f'{n} ({pc:.0f}%)', va='center')
ax.set_xlabel('Number of gaps flagged')
ax.set_title(f'Gap types in Track A feedback ({len(G)} gaps, {len(M)} emails)')
ax.set_xlim(0, s.gaps.max() * 1.25)
ax.tick_params(axis='y', length=0)
fs.fig_label(fig, 'Fig. 2', x=-0.2, y=1.0)
fs.save(fig, f'{OUT}/fig2_gap_types')
print('saved fig2_gap_types (.png, .pdf)')
