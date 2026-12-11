"""Project A: participant characteristics table (new Table 1), enrolled and completed, by track.

Usage:
    python 13_demographics.py --survey data/checkin_survey.csv --out out \
        [--aliases data/email_aliases.csv] [--overrides data/sector_overrides.csv]

Reads:
    out/participant_key.csv         pid, Name, email, Group, Track, Project Role, status, completer (script 01)
    --survey                        the "Check-In + CV/Resume Upload" form responses, exported as CSV
    --aliases (optional)            survey_email,roster_email  for people who answered the survey with a different
                                    email from the one on the roster
    --overrides (optional)          pid,sector  for participants whose sector is coded by the team
                                    (non-respondents, or free-text answers), sector = academic | practitioner
Writes (out/tables/):
    Table1_participants.csv                     the table for the manuscript (no names)
    participants_sector_by_group.csv            academics and practitioners in each group (manuscript group numbers)
    demographics_to_classify_INTERNAL.csv       participants still without a sector: fill in the overrides file
    email_aliases_to_fill_INTERNAL.csv          survey emails not on the roster: fill in roster_email, save as the aliases file
    demographics_merged_INTERNAL.csv            one row per participant (has names: keep internal)

Sector comes from "Which best describes your current work?": "Scholar/academic/student" -> academic;
"Practitioner/societal actor" -> practitioner. Free-text answers are mapped in FREE_TEXT below; anything
unmapped is listed for the team to code, as are participants who did not answer the survey.
Age, gender and race/ethnicity are summarised among survey respondents only.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--survey', required=True)
ap.add_argument('--out', default='out')
ap.add_argument('--overrides', default=None)
ap.add_argument('--aliases', default=None)
A = ap.parse_args()
T = os.path.join(A.out, 'tables'); os.makedirs(T, exist_ok=True)

RENUMBER = {1: 1, 5: 2, 7: 3, 2: 4, 4: 5, 8: 6}          # original -> manuscript group number
ACAD, PRAC = 'academic', 'practitioner'
# free-text answers to "Which best describes your current work?" -> sector (team decision; edit if needed)
FREE_TEXT = {
    'entrepreneur and engineer': PRAC,
    'illustrator/courtroom artist (retired rn/art therapist 42 yrs)': PRAC,
    'seeking employment, academic': ACAD,
    'software engineer': PRAC,
}

# ---------------------------------------------------------------- roster (the 34 enrolled participants)
key = pd.read_csv(os.path.join(A.out, 'participant_key.csv'))
key['email'] = key.email.fillna('').astype(str).str.strip().str.lower()
key['Group'] = key.Group.astype(int)
key['completer'] = key.completer.astype(str).str.lower().eq('true')

# ---------------------------------------------------------------- survey
s = pd.read_csv(A.survey)
col = lambda start: next(c for c in s.columns if c.strip().lower().startswith(start))
WORK, AGE, GENDER, RACE = col('which best describes'), col('what is your age'), col('what is your gender'), col('race/ethnicity')
EMAILS = [c for c in s.columns if 'email' in c.lower()]
s['email'] = s[EMAILS].bfill(axis=1).iloc[:, 0].fillna('').astype(str).str.strip().str.lower()
s = s[s.email != ''].copy()   # rows with no email cannot be matched
if A.aliases and os.path.exists(A.aliases):
    al = pd.read_csv(A.aliases).dropna(subset=['roster_email'])
    al = dict(zip(al.survey_email.astype(str).str.strip().str.lower(), al.roster_email.astype(str).str.strip().str.lower()))
    s['email'] = s.email.map(lambda e: al.get(e, e))
s['_t'] = pd.to_datetime(s['Timestamp'], errors='coerce')
s = s.sort_values('_t').drop_duplicates('email', keep='last')       # latest answer if someone responded twice

def sector(answer):
    a = str(answer).strip().lower()
    if a.startswith('scholar/academic'): return ACAD
    if a.startswith('practitioner/societal'): return PRAC
    return FREE_TEXT.get(a, np.nan)

s['sector_survey'] = s[WORK].map(sector)
s['age'] = pd.to_numeric(s[AGE], errors='coerce')
s['gender'] = s[GENDER].fillna('').astype(str).str.strip()
s['race'] = s[RACE].fillna('').astype(str).str.strip()

unknown = s[s.sector_survey.isna() & s[WORK].notna()][WORK].unique()
if len(unknown):
    print('Free-text work answers not yet mapped (add them to FREE_TEXT or code them in the overrides file):', list(unknown))

M = key.merge(s[['email', 'sector_survey', 'age', 'gender', 'race', WORK]], on='email', how='left')
M['responded'] = M.sector_survey.notna() | M.age.notna()
unmatched = sorted(e for e in set(s.email) - set(key.email) if e)
pd.DataFrame({'survey_email': unmatched, 'roster_email': ''}).to_csv(f'{T}/email_aliases_to_fill_INTERNAL.csv', index=False)
if unmatched:
    print(f'{len(unmatched)} survey email(s) match no enrolled participant (a different email, or not a Project A participant);'
          ' fill in email_aliases_to_fill_INTERNAL.csv and pass it as --aliases:', unmatched)

M['sector'] = M.sector_survey
if A.overrides and os.path.exists(A.overrides):
    o = pd.read_csv(A.overrides).dropna(subset=['sector'])
    o['sector'] = o.sector.astype(str).str.strip().str.lower()
    bad = o[~o.sector.isin([ACAD, PRAC])]
    if len(bad): raise SystemExit(f'overrides: sector must be "academic" or "practitioner": {bad.to_dict("records")}')
    M = M.merge(o[['pid', 'sector']].rename(columns={'sector': 'sector_override'}), on='pid', how='left')
    M['sector'] = M.sector_override.fillna(M.sector)
    M['sector_source'] = np.where(M.sector_override.notna(), 'team coding', np.where(M.sector_survey.notna(), 'survey', ''))
else:
    M['sector_source'] = np.where(M.sector_survey.notna(), 'survey', '')
M['Group_ms'] = M.Group.map(RENUMBER)

todo = M[M.sector.isna()][['pid', 'Name', 'email', 'Group_ms', 'Track', 'Project Role']]
todo.assign(sector='').to_csv(f'{T}/demographics_to_classify_INTERNAL.csv', index=False)
M.drop(columns=[WORK]).to_csv(f'{T}/demographics_merged_INTERNAL.csv', index=False)
print(f'survey respondents among the {len(M)} enrolled: {int(M.responded.sum())}; still without a sector: {len(todo)}'
      + (' (listed in demographics_to_classify_INTERNAL.csv)' if len(todo) else ''))

# ---------------------------------------------------------------- table
def race_group(r):
    """Collapsed for publication, so that no cell identifies a single person."""
    if r in ('', 'nan') or r.lower().startswith('prefer'): return 'Not reported'
    parts = [p.strip() for p in r.split(',')]
    return 'White' if parts == ['White'] else 'Another race/ethnicity or more than one'

def pct(n, d): return f'{n} ({100 * n / d:.0f}%)' if d else '0'

def column(d):
    n = len(d); r = d[d.responded]
    out = {'Participants, n': str(n),
           'Academic (scholar, academic or student), n (%)': pct(int((d.sector == ACAD).sum()), n),
           'Practitioner or societal actor, n (%)': pct(int((d.sector == PRAC).sum()), n)}
    if d.sector.isna().any():
        out['Sector not yet coded, n'] = str(int(d.sector.isna().sum()))
    out['Survey respondents, n'] = str(len(r))
    out['Age, years, mean (SD) [range]'] = (f'{r.age.mean():.1f} ({r.age.std(ddof=1):.1f}) [{r.age.min():.0f}–{r.age.max():.0f}]'
                                            if r.age.notna().sum() > 1 else '–')
    for g in ('Woman', 'Man', 'Non-binary'):
        out[f'Gender: {g}, n (%)'] = pct(int((r.gender == g).sum()), len(r))
    other = int((~r.gender.isin(['Woman', 'Man', 'Non-binary'])).sum())
    if other: out['Gender: another or not reported, n (%)'] = pct(other, len(r))
    rg = r.race.map(race_group)
    for g in ('White', 'Another race/ethnicity or more than one', 'Not reported'):
        out[f'Race/ethnicity: {g}, n (%)'] = pct(int((rg == g).sum()), len(r))
    return out

COLS = {}
for label, sub in (('Enrolled', M), ('Completed', M[M.completer])):
    for tr in ('A', 'B'):
        COLS[f'{label}: Track A' if tr == 'A' else f'{label}: Track B'] = column(sub[sub.Track == tr])
    COLS[f'{label}: Total'] = column(sub)
tab = pd.DataFrame(COLS).fillna('–')
tab.index.name = 'Characteristic'
tab.to_csv(f'{T}/Table1_participants.csv')
print('\nTable 1 (participants):\n', tab.to_string())

g = (M.assign(sector=M.sector.fillna('not yet coded'))
       .pivot_table(index=['Track', 'Group_ms'], columns='sector', values='pid', aggfunc='count', fill_value=0))
g.to_csv(f'{T}/participants_sector_by_group.csv')
print('\nSector by group (manuscript group numbers):\n', g.to_string())
