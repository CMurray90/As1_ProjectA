"""Project A: Figure 1, version 2 (study design + participants and sessions), and Table 1 feedback columns
recounted from the Sent folders.

Usage:
    python 11_figure1_v2.py --sent-dir Sent --out out [--fig-dir figures]

Reads:
    <sent-dir>/**/*.txt                                  one file per feedback email, named
                                                         "<Name> - Group <g> Session <s> - Track <A|B>.txt"
    out/tables/participant_data_availability_INTERNAL.csv  (script 10)
    out/tables/Table1_groups.csv                           (script 10)
Writes:
    <fig-dir>/Fig1_design_flow_v2.png/.pdf
    out/tables/feedback_emails_by_group_session.csv      emails per group x session, from the Sent folders
    out/tables/Table1_groups_v2.csv                      Table 1 with feedback columns from the Sent folders

Session counting: every group has 10 scheduled sessions (S1-S8, and a final meeting that covers S9-S10).
A recording that combines sessions counts once for each session it covers. All groups held all sessions;
some were not recorded (said in the figure legend). Feedback was scheduled after S1-S8, so 8 per group.

Group numbers: the Sent folders and script 10 use the original group numbers (1, 5, 7 in Track A; 2, 4, 8 in
Track B). The outputs use the manuscript numbers (Track A, Groups 1-3; Track B, Groups 4-6); see RENUMBER.
"""
import argparse, os, re
from collections import Counter
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--sent-dir', required=True)
ap.add_argument('--out', default='out')
ap.add_argument('--fig-dir', default='figures')
A = ap.parse_args()
T = os.path.join(A.out, 'tables'); os.makedirs(A.fig_dir, exist_ok=True)

ORDER = [('A', 1), ('A', 5), ('A', 7), ('B', 2), ('B', 4), ('B', 8)]
TRACK = {g: t for t, g in ORDER}
RENUMBER = {1: 1, 5: 2, 7: 3, 2: 4, 4: 5, 8: 6}  # original group number -> manuscript group number
SESSIONS_PER_GROUP = 10          # S1-S8 + final meeting covering S9-S10
FEEDBACK_SESSIONS = range(1, 9)  # feedback scheduled after S1-S8

# ------------------------------------------------------------------ count emails in the Sent folders
PAT = re.compile(r'Group\s*(\d+)\s*Session\s*(\d+)', re.I)
counts, skipped = Counter(), []
for root, _, files in os.walk(A.sent_dir):
    for f in files:
        if not f.lower().endswith('.txt'):
            continue
        m = PAT.search(f)
        if m:
            counts[(int(m.group(1)), int(m.group(2)))] += 1
        else:
            skipped.append(os.path.join(root, f))
if not counts:
    raise SystemExit(f'No feedback emails found under {A.sent_dir!r}: check the path (it should contain the Session folders).')
if skipped:
    print(f'{len(skipped)} .txt files did not match "Group <g> Session <s>" and were not counted:')
    for s in skipped: print('   ', s)

E = (pd.Series(counts, name='emails').rename_axis(['Group', 'Session']).reset_index()
     .query('Group in @TRACK').assign(Track=lambda d: d.Group.map(TRACK)))
grid = E.pivot_table(index='Group', columns='Session', values='emails', fill_value=0).reindex([g for _, g in ORDER], fill_value=0)
grid = grid.rename(index=RENUMBER)
grid.to_csv(f'{T}/feedback_emails_by_group_session.csv')
print('Feedback emails by group (rows) and session (columns):\n', grid.to_string())
unexpected = E[~E.Session.isin(FEEDBACK_SESSIONS)]
if len(unexpected):
    print('Note: emails filed under sessions outside 1-8:\n', unexpected.to_string(index=False))


def ranges(nums):
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f'{nums[i]}–{nums[j]}' if j > i else f'{nums[i]}'); i = j + 1
    return ', '.join(out) if out else 'none'


# ------------------------------------------------------------------ Table 1, feedback columns from the Sent folders
T1 = pd.read_csv(f'{T}/Table1_groups.csv')
fb_sess = {g: sorted(E[(E.Group == g) & E.Session.isin(FEEDBACK_SESSIONS)].Session) for _, g in ORDER}
T1['Sessions with feedback emails'] = T1.Group.map(lambda g: ranges(fb_sess[g]))
T1['Feedback emails sent'] = T1.Group.map(lambda g: int(E[E.Group == g].emails.sum()))
T1 = T1.drop(columns=['Transcribed session files'], errors='ignore').rename(
    columns={'Sessions with feedback emails': 'Sessions with feedback', 'Survey returns (S1 / S6 / S10)': 'Surveys returned (S1 / S6 / S10)'})
T1['Group'] = T1.Group.map(RENUMBER)
T1.to_csv(f'{T}/Table1_groups_v2.csv', index=False)
print('\nTable 1 (v2):\n', T1.to_string(index=False))

# ------------------------------------------------------------------ Panel B numbers
P = pd.read_csv(f'{T}/participant_data_availability_INTERNAL.csv')
B = {}
for tr in ('A', 'B'):
    p = P[P.Track == tr]; groups = [g for t, g in ORDER if t == tr]
    B[tr] = dict(groups=f'{RENUMBER[groups[0]]}–{RENUMBER[groups[-1]]}', enrolled=len(p), pre=int(p.pre_recording.sum()),
                 sessions=SESSIONS_PER_GROUP * len(groups),
                 fb=sum(len(set(fb_sess[g])) for g in groups), fb_of=len(FEEDBACK_SESSIONS) * len(groups),
                 emails=int(E[E.Track == tr].emails.sum()),
                 surveys='/'.join(str(int(p[f'survey_S{s}'].sum())) for s in (1, 6, 10)),
                 completed=int((p.status == 'Yes').sum()), both=int(p.both_recordings_analysed.sum()))
print('\nPanel B:\n', pd.DataFrame(B).to_string())

# ------------------------------------------------------------------ Figure (murrayfigs house style)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import murrayfigs as mf

mf.use(strict=False)
fig = plt.figure(figsize=(7.5, 8.2))
axA = fig.add_axes([0.06, 0.75, 0.90, 0.15]); axB = fig.add_axes([0.06, 0.02, 0.90, 0.58])

# Panel A: the planned design, the same for every group
cols = ['Pre', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'Final', 'Post']
X = {c: i for i, c in enumerate(cols)}
Y, FY, QY = 0.0, -0.55, 0.62
axA.plot([0, len(cols) - 1], [Y, Y], color='black', lw=1, zorder=0)
for c in ('Pre', 'Post'):
    axA.plot(X[c], Y, marker='^', ms=11, mfc=mf.WHITE, mec='black', mew=1, ls='none')
for k in range(1, 9):
    axA.plot(X[f'S{k}'], Y, marker='o', ms=8, mfc=mf.WHITE, mec='black', mew=1, ls='none')
    axA.plot(X[f'S{k}'], FY, marker='s', ms=7, mfc='black', mec='black', ls='none')
axA.add_patch(Rectangle((X['Final'] - 0.4, Y - 0.13), 0.8, 0.26, fc=mf.WHITE, ec='black', lw=1, zorder=3))
for c in ('S1', 'S6', 'Final'):
    axA.plot(X[c], QY, marker='D', ms=7, mfc=mf.MID, mec='black', ls='none')
axA.set_xticks(range(len(cols)), cols); axA.tick_params(axis='x', length=0)
axA.set_yticks([]); axA.set_xlim(-0.6, len(cols) - 0.4); axA.set_ylim(-0.85, 0.9)
for s in ('left', 'right', 'top', 'bottom'): axA.spines[s].set_visible(False)
h = [plt.Line2D([], [], marker='^', ms=9, mfc=mf.WHITE, mec='black', ls='none', label='Monologue'),
     plt.Line2D([], [], marker='o', ms=7, mfc=mf.WHITE, mec='black', ls='none', label='Session'),
     plt.Line2D([], [], marker='s', ms=7, mfc='black', mec='black', ls='none', label='Feedback email'),
     plt.Line2D([], [], marker='D', ms=7, mfc=mf.MID, mec='black', ls='none', label='Questionnaire')]
axA.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=4, columnspacing=1.6, handletextpad=0.4)
axA.set_title('Study design', pad=10)
mf.panel_label(axA, 'A.', x=-0.04, y=1.12)

# Panel B: participants and sessions, square-cornered boxes
axB.set_xlim(0, 2); axB.set_ylim(0, 7.6); axB.axis('off')
W, H = 0.80, 0.70
rows = [('head', lambda t: (f"Track {t}: {'gap feedback' if t == 'A' else 'sham summary'}", f"Groups {B[t]['groups']}")),
        ('box', lambda t: ('Enrolled', f"n = {B[t]['enrolled']}")),
        ('box', lambda t: ('Pre monologue recorded', f"n = {B[t]['pre']}")),
        ('box', lambda t: (f"Group sessions held: {B[t]['sessions']}", f"Feedback sent after {B[t]['fb']} of {B[t]['fb_of']}")),
        ('box', lambda t: ('Surveys returned, S1/S6/S10', B[t]['surveys'])),
        ('box', lambda t: ('Completed the study', f"n = {B[t]['completed']}")),
        ('end', lambda t: ('Both monologues recorded', f"n = {B[t]['both']}"))]
for c, tr in enumerate(('A', 'B')):
    x = 0.5 + c
    for i, (kind, fn) in enumerate(rows):
        y = 7.0 - i * 1.08
        top, bottom = fn(tr)
        axB.add_patch(Rectangle((x - W / 2, y - H / 2), W, H, fc=mf.LIGHT if kind in ('head', 'end') else mf.WHITE, ec='black', lw=1))
        axB.text(x, y + 0.14, top, ha='center', va='center', fontsize=9.5, fontweight='bold' if kind == 'head' else 'normal')
        axB.text(x, y - 0.16, bottom, ha='center', va='center', fontsize=9.5 if kind == 'head' else 10,
                 fontweight='normal' if kind == 'head' else 'bold')
        if i < len(rows) - 1:
            axB.annotate('', xy=(x, y - 1.08 + H / 2 + 0.02), xytext=(x, y - H / 2),
                         arrowprops=dict(arrowstyle='-|>', color='black', lw=1, shrinkA=0, shrinkB=0))
axB.set_title('Participants and sessions', pad=10)
mf.panel_label(axB, 'B.', x=-0.04, y=1.035)
fig.text(0.01, 0.995, 'Fig. 1', fontsize=plt.rcParams['font.size'] + 9, fontweight='bold', ha='left', va='top')
# Methods: Fig1_design_flow_v2.png
# 1. Panel A shows the planned schedule, the same for every group: a monologue before Session 1 and after the final session, Sessions 1-8, and a final meeting covering Sessions 9-10.
# 2. Feedback emails were scheduled after Sessions 1-8; questionnaires at Sessions 1, 6 and the final session.
# 3. Panel B counts participants per track from the participant table made by script 10.
# 4. Sessions held counts 10 scheduled sessions per group, a combined meeting counting once for each session it covers.
# 5. Feedback sent counts the group sessions (of Sessions 1-8) with at least one email in the Sent folders, which hold one text file per email named by group and session.
mf.save(fig, f'{A.fig_dir}/Fig1_design_flow_v2')
print(f'\nsaved {A.fig_dir}/Fig1_design_flow_v2 (.png, .pdf) and {T}/Table1_groups_v2.csv')
