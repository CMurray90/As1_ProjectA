"""Group-level quantitative summaries for the joint display (new main-text table).

Reads the CSVs the pipeline already wrote and summarizes each group, descriptively only
(no models, no p values: groups have 1-4 completers). Groups use the manuscript numbers
(Track A, Groups 1-3; Track B, Groups 4-6).

Usage:  python 14_joint_display_quant.py --out out

Reads (all under --out):
    participant_key.csv                         roster: group, track, topic, role, completer
    participants_sector_by_group.csv            academics / practitioners per group (13_demographics.py; optional)
    questionnaires_long.csv                     01_questionnaires_clean_score.py
    session_trajectories_data.csv               06_sessions_trajectories.py
    prepost/prepost_convergence.csv             09_prepost_analysis.py
    prepost/S4_session_specificity.csv          09_prepost_analysis.py
    prepost/S4_lsm.csv                          09_prepost_analysis.py

Writes (out/joint_display/):
    joint_display_quant.csv           display table: one row per measure, one column per group (text, ready to paste)
    joint_display_quant_numeric.csv   the same numbers unrounded, one row per group, with every n
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='out')
A = ap.parse_args()
O = A.out
T = f'{O}/joint_display'; os.makedirs(T, exist_ok=True)

RENUMBER = {1: 1, 5: 2, 7: 3, 2: 4, 4: 5, 8: 6}      # original group number -> manuscript group number
GROUPS = [1, 2, 3, 4, 5, 6]

TOPIC = {'EcoMed': 'Ecological Medicine', 'Non-human': 'Non-Human'}   # roster short names -> manuscript names

def slope(x, y):
    """Least-squares slope of y on x (per session); NaN if fewer than 2 distinct x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.polyfit(x, y, 1)[0] if len(np.unique(x)) > 1 else np.nan

# ---------------------------------------------------------------- roster and context
key = pd.read_csv(f'{O}/participant_key.csv')
key['G'] = key.Group.map(RENUMBER)
assert key.G.notna().all(), 'participant_key.csv has a group number not in RENUMBER'
R = {g: {} for g in GROUPS}
for g, d in key.groupby('G'):
    R[g].update(track=d.Track.iloc[0], topic=d.Topic.iloc[0],
                facilitator='Researcher (C.H.M.), not blind' if g == 1 else 'Council member, blind',
                enrolled=len(d), completed=int(d.completer.sum()))

sec_file = f'{O}/participants_sector_by_group.csv'
if os.path.exists(sec_file):
    # 13_demographics.py writes a pivot table (two header lines); rebuild it from the raw text
    raw = pd.read_csv(sec_file, header=None, dtype=str).fillna('')
    head = list(raw.iloc[0]); rows = raw[raw[1].str.strip().str.fullmatch(r'\d+')]
    for _, r in rows.iterrows():
        vals = {head[j]: int(float(r[j])) for j in range(2, len(head)) if head[j] and r[j] != ''}
        R[int(r[1])].update(academics=vals.get('academic', 0), practitioners=vals.get('practitioner', 0))
else:
    print(f'note: {sec_file} not found; run 13_demographics.py for the sector rows')

# ---------------------------------------------------------------- questionnaires (shared understanding and the four scales)
q = pd.read_csv(f'{O}/questionnaires_long.csv')
q = q.drop(columns=[c for c in ('Group', 'completer') if c in q.columns]).merge(key[['pid', 'G']], on='pid', how='left')
assert q.G.notna().all(), 'some questionnaire rows have no group: check pid against participant_key.csv'
for g, d in q.groupby('G'):
    for y in ('VAS', 'KI', 'TTURC_collab', 'TTURC_trust', 'TTURC_TDI'):
        s1, s10 = d[d.session == 1][y].dropna(), d[d.session == 10][y].dropna()
        w = d.pivot_table(index='pid', columns='session', values=y)
        within = (w[10] - w[1]).dropna() if {1, 10} <= set(w.columns) else pd.Series(dtype=float)
        R[g].update({f'{y}_S1': s1.mean(), f'{y}_S1_n': len(s1), f'{y}_S10': s10.mean(), f'{y}_S10_n': len(s10),
                     f'{y}_within_change': within.mean() if len(within) else np.nan, f'{y}_within_n': len(within)})

# ---------------------------------------------------------------- session-level convergence (same participant-sessions as Fig 4A, C)
s = pd.read_csv(f'{O}/session_trajectories_data.csv').dropna(subset=['distance'])
s['G'] = s.group.map(RENUMBER)
for g, d in s.groupby('G'):
    R[g].update(lsm_slope=slope(d.sess, d.lsm), dist_slope=slope(d.sess, d.distance),
                sess_n_sessions=d.sess.nunique(), sess_n_participants=d.pid.nunique(), sess_n_obs=len(d))

# ---------------------------------------------------------------- pre/post monologues (completers with both recordings)
def prepost(file, y, prefix):
    p = pd.read_csv(file)
    p['G'] = p.Group.map(RENUMBER)
    for g, d in p.groupby('G'):
        w = d.pivot_table(index='pid', columns='phase', values=y)
        ch = (w['post'] - w['pre']).dropna() if {'pre', 'post'} <= set(w.columns) else pd.Series(dtype=float)
        R[g].update({f'{prefix}_change': ch.mean() if len(ch) else np.nan, f'{prefix}_n': len(ch)})

prepost(f'{O}/prepost/prepost_convergence.csv', 'distance', 'mono_dist')
prepost(f'{O}/prepost/S4_session_specificity.csv', 'specificity', 'mono_spec')
prepost(f'{O}/prepost/S4_lsm.csv', 'lsm', 'mono_lsm')

# ---------------------------------------------------------------- AI feedback received (Track A gap counts; Track B counts are in Supplementary Table S1)
for f in ('feedback_gaps.csv', 'feedback_emails.csv'):
    if not os.path.exists(f'{O}/{f}'): print(f'note: {O}/{f} not found; feedback row left blank')
if os.path.exists(f'{O}/feedback_gaps.csv') and os.path.exists(f'{O}/feedback_emails.csv'):
    gaps = pd.read_csv(f'{O}/feedback_gaps.csv'); ems = pd.read_csv(f'{O}/feedback_emails.csv')
    for g, n in gaps.group.map(RENUMBER).value_counts().items(): R[g]['gaps'] = int(n)
    for g, n in ems.group.map(RENUMBER).value_counts().items(): R[g]['emails'] = int(n)

N = pd.DataFrame(R).T
N.index.name = 'Group'
N.to_csv(f'{T}/joint_display_quant_numeric.csv')

# ---------------------------------------------------------------- display table (groups as columns)
def f(v, nd, sign=False):
    if pd.isna(v): return '–'
    return f'{v:+.{nd}f}'.replace('-', '−') if sign else f'{v:.{nd}f}'

THRESH = 0.02          # smallest change (from Session 1 to the final session) reported as a change
SPAN = 9               # Session 1 to the final session (coded 10)
MIN_SESSIONS = 4       # fewer transcribed sessions than this: too few to judge

def trend(slope, n_sessions, toward_group_is_up, up_word, down_word):
    if pd.isna(slope) or n_sessions < MIN_SESSIONS: return 'Too few sessions'
    total = slope * SPAN
    if abs(total) < THRESH: return 'Little change'
    return up_word if (total > 0) == toward_group_is_up else down_word

def cell(g, row):
    r = N.loc[g]
    get = lambda k: r[k] if k in r.index else np.nan
    if row == 'Track': return 'A (experimental)' if r.track == 'A' else 'B (sham)'
    if row == 'Topic': return TOPIC.get(r.topic, r.topic)
    if row == 'Facilitator': return r.facilitator
    if row == 'Enrolled / completed': return f'{int(r.enrolled)} / {int(r.completed)}'
    if row == 'Practitioners / academics':
        return '–' if pd.isna(get('practitioners')) else f'{int(get("practitioners"))} / {int(get("academics"))}'
    if row == 'Shared understanding (0–100), Session 1 → 10':
        if pd.isna(get('VAS_S1')) or pd.isna(get('VAS_S10')): return '–'
        return f'{get("VAS_S1"):.0f} → {get("VAS_S10"):.0f}'
    if row == 'Knowledge integration (1–5), Session 1 → 10':
        if pd.isna(get('KI_S1')) or pd.isna(get('KI_S10')): return '–'
        return f'{get("KI_S1"):.1f} → {get("KI_S10"):.1f}'
    if row == 'Speaking style over the sessions':
        return trend(get('lsm_slope'), get('sess_n_sessions'), True, 'Became more alike', 'Became less alike')
    if row == 'Content over the sessions':
        return trend(get('dist_slope'), get('sess_n_sessions'), False, 'Moved closer', 'Drifted apart')
    if row == 'AI feedback received':
        if r.track == 'B': return 'Sham summaries (see Supplementary Table S1)'
        return '–' if pd.isna(get('gaps')) else f'{int(get("gaps"))} gaps flagged in {int(get("emails"))} emails'
    if row == 'Style matching, change per session':
        return f'{f(get("lsm_slope"), 4, True)} ({int(get("sess_n_sessions"))} sessions)' if not pd.isna(get('lsm_slope')) else '–'
    if row == 'Semantic distance, change per session':
        return f'{f(get("dist_slope"), 4, True)} ({int(get("sess_n_sessions"))} sessions)' if not pd.isna(get('dist_slope')) else '–'
    if row == 'Monologue distance to groupmates, pre → post':
        n = int(get('mono_dist_n')) if not pd.isna(get('mono_dist_n')) else 0
        return f'{f(get("mono_dist_change"), 3, True)} (n = {n})' if n else 'not computed (n = 1)'
    if row == 'Own-group specificity, pre → post':
        n = int(get('mono_spec_n')) if not pd.isna(get('mono_spec_n')) else 0
        return f'{f(get("mono_spec_change"), 3, True)} (n = {n})' if n else '–'

ROWS = ['Track', 'Topic', 'Shared understanding (0–100), Session 1 → 10', 'Knowledge integration (1–5), Session 1 → 10',
        'Speaking style over the sessions', 'Content over the sessions', 'AI feedback received']
D = pd.DataFrame({f'Group {g}': [cell(g, row) for row in ROWS] for g in GROUPS}, index=ROWS)
D.index.name = 'Measure'
D.to_csv(f'{T}/joint_display_quant.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
print(D.to_string())
print(f'\nwritten: {T}/joint_display_quant.csv, {T}/joint_display_quant_numeric.csv')
