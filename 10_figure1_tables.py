"""Project A: Figure 1 (design + participant flow), Tables 1-3 and the supplementary tables.

Usage:
    python 10_figure1_tables.py --out out --data data [--fig-dir figures]

Reads:
    data/roster_raw.csv                      Project Manager export (Project A tab): roster, pre-recording, feedback-email dates
    out/participant_key.csv                  pid, group, track, role, completion (script 01)
    out/questionnaires_long.csv              survey responses (script 01)
    out/lmm_results.csv, alpha.csv, blinding.csv, blinding_reasons.csv, bfi.csv   (script 02)
    out/session_inventory.csv, session_utterances_mapped.csv                     (scripts 04-05)
    out/feedback_gaps.csv, feedback_gap_types.csv, feedback_gaps_by_session.csv, feedback_gaps_by_group.csv (script 08)
    out/prepost/prepost_texts.csv            who has both monologues (script 09)
Writes:
    <fig-dir>/Fig1_design_flow.png/.pdf
    out/tables/Table1_groups.csv, Table2_gap_types.csv, Table2_quote_candidates.csv, Table3_questionnaires.csv,
    out/tables/S_*.csv, out/tables/participant_data_availability_INTERNAL.csv (names removed, but keep internal)
    out/tables/ProjectA_Tables_1-3.docx, out/tables/ProjectA_Supplementary_Tables.docx   (Arial 11, black)
"""
import argparse, os, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='out')
ap.add_argument('--data', default='data')
ap.add_argument('--fig-dir', default='figures')
A = ap.parse_args()
T = os.path.join(A.out, 'tables'); os.makedirs(T, exist_ok=True); os.makedirs(A.fig_dir, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(A.out, f))

key = rd('participant_key.csv')
roster = pd.read_csv(os.path.join(A.data, 'roster_raw.csv'))
roster['Group'] = roster.Group.astype(int)
roster = roster.merge(key[['pid', 'email']], left_on=roster.Email.str.strip().str.lower(), right_on=key.email.str.strip().str.lower(), how='left')
q = rd('questionnaires_long.csv')
inv = rd('session_inventory.csv')
utt = rd('session_utterances_mapped.csv')
pp_path = os.path.join(A.out, 'prepost', 'prepost_texts.csv')
both = set(pd.read_csv(pp_path).pid) if os.path.exists(pp_path) else set(key[key.completer].pid)

ORDER = [('A', 1), ('A', 5), ('A', 7), ('B', 2), ('B', 4), ('B', 8)]
TOPIC = key.drop_duplicates('Group').set_index('Group').Topic.to_dict()
EMAIL_COLS = [f'S{k} Email' for k in range(1, 9)]
sent = lambda s: s.notna() & (s.astype(str).str.strip() not in ('', '-')) if False else s.notna() & ~s.astype(str).str.strip().isin(['', '-', 'nan'])


def ranges(nums):
    """[1,2,3,5,6] -> '1-3, 5-6' with en dashes."""
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f'{nums[i]}–{nums[j]}' if j > i else f'{nums[i]}'); i = j + 1
    return ', '.join(out) if out else 'none'


# ------------------------------------------------------------------ participant-level availability (internal)
fb = pd.DataFrame({c: sent(roster[c]) for c in EMAIL_COLS})
roster['n_feedback_emails'] = fb.sum(axis=1)
roster['feedback_sessions'] = fb.apply(lambda r: ranges([i + 1 for i, v in enumerate(r) if v]), axis=1)
roster['pre_recording'] = roster['Pre.mp4'].astype(str).str.strip().eq('Yes')
spoke = utt[utt.pid.astype(str).str.match(r'^P\d+$')].groupby('pid').file.nunique().rename('session_files_spoken')
surv = q.pivot_table(index='pid', columns='session', values='VAS', aggfunc='size').reindex(columns=[1, 6, 10]).notna()
surv.columns = [f'survey_S{c}' for c in surv.columns]
P = (key[['pid', 'Group', 'Track', 'Topic', 'Project Role', 'status', 'completer']]
     .merge(roster[['pid', 'pre_recording', 'n_feedback_emails', 'feedback_sessions']], on='pid', how='left')
     .merge(spoke, on='pid', how='left').merge(surv, on='pid', how='left'))
P['both_recordings_analysed'] = P.pid.isin(both)
P = P.fillna({'session_files_spoken': 0}).fillna(False)
P.to_csv(f'{T}/participant_data_availability_INTERNAL.csv', index=False)

# ------------------------------------------------------------------ Table 1: groups by track
rows = []
for tr, g in ORDER:
    p = P[P.Group == g]; r = roster[roster.Group == g]
    files = inv[inv.group == g].file.str.replace(f'G{g}_S', '', regex=False).tolist()
    fsess = [k + 1 for k, c in enumerate(EMAIL_COLS) if sent(r[c]).any()]
    rows.append({'Track': 'A (gap feedback)' if tr == 'A' else 'B (sham)', 'Group': g, 'Topic': TOPIC[g],
                 'Facilitator': 'Researcher (C.H.M.), not blind' if g == 1 else 'Council member, blind',
                 'Enrolled': len(p), 'Completed': int((p.status == 'Yes').sum()),
                 'Both recordings': int(p.both_recordings_analysed.sum()),
                 'Sessions with feedback emails': ranges(fsess), 'Feedback emails sent': int(r.n_feedback_emails.sum()),
                 'Survey returns (S1 / S6 / S10)': ' / '.join(str(int(p[f'survey_S{s}'].sum())) for s in (1, 6, 10)),
                 'Transcribed session files': len(files)})
T1 = pd.DataFrame(rows)
tot = T1.groupby('Track', sort=False)[['Enrolled', 'Completed', 'Both recordings', 'Feedback emails sent']].sum().reset_index()
T1.to_csv(f'{T}/Table1_groups.csv', index=False)
print('Table 1 totals by track:\n', tot.to_string(index=False))

# ------------------------------------------------------------------ Table 2: gap types (definitions as sent to participants, from N.S.'s prompt)
DEF = {'Language gaps': 'Differences in word choice, fluency or communication style make shared understanding harder.',
       'Jargon overload': 'Specialized terms, acronyms or field-specific language are used without enough explanation for non-experts.',
       'Silent misunderstandings': 'Silence, hesitation, low response or moving on too quickly suggests something may not have landed clearly.',
       'Concept bridging': 'Ideas need translation between expert discussion and another audience, context or practical use.',
       'Framing asymmetry': 'Speakers define the same issue through different goals, priorities or lenses.',
       'Assumption opacity': 'Important assumptions are left unstated, making alignment or agreement harder.',
       'Value-coded language': 'Words carry implied judgments, priorities or values that may mean different things to different speakers.',
       'Narrative gaps': 'Missing context, sequence or reasoning makes the speaker’s point harder to follow.',
       'Scale mismatch': 'Speakers operate at different levels, such as big-picture systems versus specific tasks or details.',
       'Precision imbalance': 'Speakers use very different levels of specificity, from too vague to overly technical.'}
gt = rd('feedback_gap_types.csv'); gaps = rd('feedback_gaps.csv')
gaps['qwords'] = gaps.quote.astype(str).str.split().str.len()
cand = []
for t in gt.gap_type:
    d = gaps[(gaps.gap_type == t) & gaps.qwords.between(6, 30)].drop_duplicates('pid')        # one per participant, readable length
    d = d.sort_values(['qwords']).head(5)
    for i, r in enumerate(d.itertuples(), 1):
        cand.append(dict(gap_type=t, candidate=i, group=r.group, session=r.session, quote=r.quote, why_flagged=r.why))
CAND = pd.DataFrame(cand); CAND.to_csv(f'{T}/Table2_quote_candidates.csv', index=False)
T2 = pd.DataFrame([{'Gap type': t, 'Definition (as given to participants)': DEF.get(t, ''),
                    'Gaps, n (%)': f'{int(n)} ({pc:.0f}%)', 'Participants flagged': int(pf),
                    'Example quote (candidate 1; team to choose)': CAND[(CAND.gap_type == t) & (CAND.candidate == 1)].quote.squeeze() if (CAND.gap_type == t).any() else ''}
                   for t, n, pc, pf in gt[['gap_type', 'gaps', 'percent', 'participants_flagged']].itertuples(index=False)])
T2.to_csv(f'{T}/Table2_gap_types.csv', index=False)

# ------------------------------------------------------------------ Table 3: questionnaire mixed models
lm = rd('lmm_results.csv')
NAMES = {'VAS': 'Shared understanding (VAS, 0–100)', 'KI': 'Knowledge integration (1–5)',
         'TTURC_collab': 'Satisfaction with collaboration (1–5)', 'TTURC_trust': 'Trust and respect (1–5)',
         'TTURC_TDI': 'Transdisciplinary integration (1–5)'}
f2 = lambda x, k=2: f'{x:.{k}f}'
fp = lambda p: '<.001' if p < .001 else f'{p:.2f}'.lstrip('0') if p >= .01 else f'{p:.3f}'.lstrip('0')
main = lm[lm.analysis == 'All with any data'].set_index('outcome')
T3 = pd.DataFrame([{'Outcome': NAMES[o],
                    'Track A, S1 / S6 / S10': ' / '.join(f2(main.loc[o, c], 1 if o == 'VAS' else 2) for c in ('A1', 'A6', 'A10')),
                    'Track B, S1 / S6 / S10': ' / '.join(f2(main.loc[o, c], 1 if o == 'VAS' else 2) for c in ('B1', 'B6', 'B10')),
                    'Change A': f2(main.loc[o, 'chgA'], 1 if o == 'VAS' else 2), 'Change B': f2(main.loc[o, 'chgB'], 1 if o == 'VAS' else 2),
                    'Difference A − B (95% CI)': f"{f2(main.loc[o, 'est'], 1 if o == 'VAS' else 2)} ({f2(main.loc[o, 'lo'], 1 if o == 'VAS' else 2)} to {f2(main.loc[o, 'hi'], 1 if o == 'VAS' else 2)})",
                    'p': fp(main.loc[o, 'p']), 'Observations / participants': f"{int(main.loc[o, 'n_obs'])} / {int(main.loc[o, 'n_pid'])}"}
                   for o in NAMES if o in main.index])
T3.to_csv(f'{T}/Table3_questionnaires.csv', index=False)
bl = rd('blinding.csv').set_index('Track')
blind_note = ('Blinding check (Session 10): ' + '; '.join(
    f"{t.split(' (')[0]}: " + ', '.join(f"{int(bl.loc[t, c])} guessed {c.lower()}" for c in bl.columns) for t in bl.index) + '.')
T3_note = ('Values are model-estimated means at Sessions 1, 6 and 10 from linear mixed-effects models (session × track, '
           'random intercept for participant), using all participants with any data. Change is Session 1 to Session 10; '
           'the difference is the Track A minus Track B change, from the session × track interaction. ' + blind_note)

# ------------------------------------------------------------------ supplementary tables
S = {}
s1 = lm.copy(); s1['outcome'] = s1.outcome.map(lambda o: NAMES.get(o, 'Transdisciplinary integration, 12 items (1–5)'))
S['S_questionnaire_sensitivity'] = s1[['outcome', 'analysis', 'n_obs', 'n_pid', 'chgA', 'chgB', 'est', 'lo', 'hi', 'p']].round(3).rename(columns={
    'outcome': 'Outcome', 'analysis': 'Analysis', 'n_obs': 'Observations', 'n_pid': 'Participants', 'chgA': 'Change A', 'chgB': 'Change B',
    'est': 'Difference A − B', 'lo': '95% CI low', 'hi': '95% CI high', 'p': 'p'})
al = rd('alpha.csv'); al['scale'] = al.scale.map(NAMES).fillna(al.scale)
S['S_reliability_alpha'] = al.rename(columns={'scale': 'Scale', '1': 'Session 1', '6': 'Session 6', '10': 'Session 10'})
S['S_blinding_guesses'] = rd('blinding.csv')
S['S_blinding_reasons'] = rd('blinding_reasons.csv').drop(columns=['pid'], errors='ignore').rename(
    columns={'Track': 'Track', 'guess': 'Guess', 'blind_reason': 'Reason given'})
b = pd.read_csv(os.path.join(A.out, 'bfi.csv'), header=[0, 1], index_col=0)
S['S_BFI_by_track'] = pd.DataFrame({tr.split('_')[1]: [f"{b.loc[t, (tr, 'mean')]:.2f} ({b.loc[t, (tr, 'std')]:.2f})" for t in b.index]
                                    for tr in dict.fromkeys(c[0] for c in b.columns)}, index=[f'Track {t}' for t in b.index]).reset_index().rename(columns={'index': 'Track'})
S['S_transcript_inventory'] = inv.rename(columns={'file': 'Transcript file', 'group': 'Group', 'track': 'Track', 'speakers': 'Speakers',
                                                  'participant_words': 'Participant words', 'researcher_words': 'Researcher words'})
S['S_gap_types_by_session'] = rd('feedback_gaps_by_session.csv').rename(columns={'gap_type': 'Gap type'})
S['S_gap_types_by_group'] = rd('feedback_gaps_by_group.csv').rename(columns={'gap_type': 'Gap type', '1': 'Group 1', '5': 'Group 5', '7': 'Group 7'})
for k, v in S.items(): v.to_csv(f'{T}/{k}.csv', index=False)

# ------------------------------------------------------------------ Word files (Arial 11, black)
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.section import WD_ORIENT


def new_doc(landscape=True):
    doc = Document()
    st = doc.styles['Normal']; st.font.name = 'Arial'; st.font.size = Pt(11); st.font.color.rgb = RGBColor(0, 0, 0)
    st.element.rPr.rFonts.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia', 'Arial')
    if landscape:
        s = doc.sections[0]; s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = s.page_height, s.page_width
    return doc


def add_table(doc, title, df, note=None, size=9):
    p = doc.add_paragraph(); r = p.add_run(title); r.bold = True
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = 'Table Grid'
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ''; run = cell.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(size)
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''; run = cells[i].paragraphs[0].add_run('' if pd.isna(v) else str(v)); run.font.size = Pt(size)
    if note:
        n = doc.add_paragraph(); rn = n.add_run(note); rn.font.size = Pt(size)
    doc.add_paragraph()


doc = new_doc()
add_table(doc, 'Table 1. Groups and data available, by track.', T1,
          'Completed = final survey and final recording. Both recordings = pre and post monologues both recorded. '
          'Feedback emails: gap feedback in Track A, sham feedback in Track B, as logged in the project tracker.')
add_table(doc, 'Table 2. Terminology gap types identified by the AI system in Track A feedback.', T2,
          'Definitions are the one-sentence explanations included in participants’ feedback emails. Example quotes are '
          'candidates for the authors to confirm (alternatives in Table2_quote_candidates.csv).')
add_table(doc, 'Table 3. Questionnaire outcomes by track.', T3, T3_note)
doc.save(f'{T}/ProjectA_Tables_1-3.docx')
doc = new_doc()
titles = {'S_questionnaire_sensitivity': 'Questionnaire models: sensitivity analyses', 'S_reliability_alpha': 'Internal consistency (Cronbach’s α)',
          'S_blinding_guesses': 'Blinding check: guessed condition by actual track', 'S_blinding_reasons': 'Blinding check: reasons given',
          'S_BFI_by_track': 'Big Five Inventory by track, mean (SD), Session 10', 'S_transcript_inventory': 'Session transcript inventory',
          'S_gap_types_by_session': 'Gap types by session (Track A)', 'S_gap_types_by_group': 'Gap types by group (Track A)'}
for i, (k, v) in enumerate(S.items(), 1):
    add_table(doc, f'Supplementary Table S{i}. {titles[k]}.', v, size=8)
doc.save(f'{T}/ProjectA_Supplementary_Tables.docx')
print('saved tables to', T)

# ------------------------------------------------------------------ Figure 1 (murrayfigs house style)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import murrayfigs as mf

mf.use(strict=False)
fig = plt.figure(figsize=(12, 5.6))
axA = fig.add_axes([0.05, 0.12, 0.52, 0.72]); axB = fig.add_axes([0.62, 0.04, 0.37, 0.80])

# Panel A: design grid
cols = ['Pre', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'Final', 'Post']
labels = [f'Group {g} ({TOPIC[g]})' for _, g in ORDER]
for y, (tr, g) in enumerate(ORDER):
    yy = len(ORDER) - 1 - y + (0.4 if tr == 'A' else 0)
    r = roster[roster.Group == g]
    axA.plot([0, len(cols) - 1], [yy, yy], color=mf.LIGHT, lw=1, zorder=0)
    for x in (0, len(cols) - 1):
        axA.plot(x, yy, marker='^', ms=9, mfc=mf.WHITE, mec='black', mew=1, ls='none')
    for k in range(1, 10):
        axA.plot(k, yy, marker='o', ms=6, mfc=mf.WHITE, mec='black', mew=0.8, ls='none')
    for k, c in enumerate(EMAIL_COLS, 1):
        if sent(r[c]).any():
            axA.plot(k, yy, marker='s', ms=9, mfc=mf.BLACK, mec='black', ls='none')
    axA.text(-0.7, yy, labels[y], ha='right', va='center')
ys = [len(ORDER) - 1 - y + (0.4 if tr == 'A' else 0) for y, (tr, _) in enumerate(ORDER)]
axA.text(-0.7, max(ys) + 0.65, 'Track A (gap feedback)', ha='right', va='center', fontweight='bold')
axA.text(-0.7, ys[3] + 0.75, 'Track B (sham)', ha='right', va='center', fontweight='bold')
QY = max(ys) + 1.45
axA.text(-0.7, QY, 'Questionnaires (all groups)', ha='right', va='center')
for k in (1, 6, 9):
    axA.plot(k, QY, marker='D', ms=7, mfc=mf.MID, mec='black', ls='none')
axA.set_xticks(range(len(cols)), cols); axA.set_yticks([])
axA.set_xlim(-0.5, len(cols) - 0.5); axA.set_ylim(-0.7, max(ys) + 1.9)
for s in ('left',): axA.spines[s].set_visible(False)
axA.set_title('Study design', pad=18)
h = [plt.Line2D([], [], marker='^', ms=9, mfc=mf.WHITE, mec='black', ls='none', label='Monologue recording'),
     plt.Line2D([], [], marker='o', ms=6, mfc=mf.WHITE, mec='black', ls='none', label='Co-framing session'),
     plt.Line2D([], [], marker='s', ms=9, mfc=mf.BLACK, mec='black', ls='none', label='Feedback email sent after session'),
     plt.Line2D([], [], marker='D', ms=7, mfc=mf.MID, mec='black', ls='none', label='Questionnaires')]
axA.legend(handles=h, loc='upper center', bbox_to_anchor=(0.45, -0.1), ncol=2, columnspacing=1.5)
mf.panel_label(axA, 'A.', x=-0.45, y=1.03)

# Panel B: participant flow by track
axB.set_xlim(0, 2); axB.set_ylim(0, 7.3); axB.axis('off')
steps = [('Enrolled', lambda p: len(p)),
         ('Pre-recording made', lambda p: int(p.pre_recording.sum())),
         ('Questionnaire, Session 1', lambda p: int(p.survey_S1.sum())),
         ('Questionnaire, Session 6', lambda p: int(p.survey_S6.sum())),
         ('Questionnaire, Session 10', lambda p: int(p.survey_S10.sum())),
         ('Completed the study', lambda p: int((p.status == 'Yes').sum())),
         ('Both monologues recorded', lambda p: int(p.both_recordings_analysed.sum()))]
for c, (tr, name) in enumerate((('A', 'Track A'), ('B', 'Track B'))):
    p = P[P.Track == tr]; x = 0.5 + c
    axB.text(x, 7.05, name, ha='center', va='center', fontweight='bold')
    for i, (lab, fn) in enumerate(steps):
        y = 6.3 - i * 0.98
        axB.add_patch(FancyBboxPatch((x - 0.44, y - 0.33), 0.88, 0.66, boxstyle='round,pad=0.01,rounding_size=0.05',
                                     fc=mf.WHITE if i not in (0, 6) else mf.LIGHT, ec='black', lw=1))
        axB.text(x, y + 0.1, lab, ha='center', va='center', fontsize=9)
        axB.text(x, y - 0.16, f'n = {fn(p)}', ha='center', va='center', fontsize=10, fontweight='bold')
        if i < len(steps) - 1:
            axB.annotate('', xy=(x, y - 0.6), xytext=(x, y - 0.35), arrowprops=dict(arrowstyle='-|>', color='black', lw=1))
axB.set_title('Participants and data', pad=18)
mf.panel_label(axB, 'B.', x=-0.02, y=1.03)
axA.text(-0.45, 1.17, 'Fig. 1', transform=axA.transAxes, fontsize=plt.rcParams['font.size'] + 9, fontweight='bold', ha='left', va='bottom')
# Methods: Fig1_design_flow.png
# 1. Panel A: rows are the six co-framing groups; columns are the pre recording, Sessions 1-8, the final session (Sessions 9-12 combined) and the post recording.
# 2. A black square marks a session after which at least one member of the group was sent a feedback email, from the project tracker (Project Manager export).
# 3. Questionnaires were given at Sessions 1, 6 and the final session.
# 4. Panel B: counts per track of enrolled participants, pre-recordings, questionnaire returns at each timepoint, completers and participants with both monologues recorded.
mf.save(fig, f'{A.fig_dir}/Fig1_design_flow')
print(f'saved {A.fig_dir}/Fig1_design_flow (.png, .pdf)')
