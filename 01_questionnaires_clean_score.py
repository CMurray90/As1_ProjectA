"""Project A questionnaires: clean, map to roster, score.
Usage: python3 -I clean_score.py <data_dir> <out_dir>
"""
import sys, re
import numpy as np, pandas as pd

D, OUT = sys.argv[1], sys.argv[2]

# ---------- roster ----------
r = pd.read_csv(f'{D}/roster_raw.csv')
r['email'] = r['Email'].str.strip().str.lower()
r['status'] = r['Noam to provide $150?'].fillna('Not completed')
r['completer'] = r['status'].eq('Yes')
r['Group'] = r['Group'].astype(float).astype(int)
r = r.reset_index(drop=True)
r['pid'] = ['P%02d' % (i + 1) for i in range(len(r))]
roster = r[['pid', 'Name', 'email', 'Group', 'Track', 'Project Role', 'Topic', 'status', 'completer']].copy()
roster['Name'] = roster['Name'].str.strip()

from private_maps import load as _load_private
ALIAS = _load_private()['survey_email_alias']   # misspelled or alternate survey emails -> roster email

LIK5 = {'Excellent': 5, 'Good': 4, 'Satisfactory': 3, 'Poor': 2, 'Inadequate': 1}


def parse_vas(v):
    """Return (value, note). Numbers kept; '75%' -> 75; stated range -> midpoint; prose -> NaN."""
    if pd.isna(v):
        return np.nan, ''
    s = str(v).strip()
    if re.fullmatch(r'\d+(\.\d+)?%?', s):
        return float(s.rstrip('%')), ''
    m = re.search(r'(\d+)\s*-\s*(\d+)\s*%?', s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2, f'range "{m.group(0)}" -> midpoint'
    m = re.match(r'\s*(\d+)\s*%', s)
    if m:
        return float(m.group(1)), 'leading percentage kept, comment dropped'
    return np.nan, 'free text, no number -> missing'


rows, log = [], []
for sess, fn in [(1, 's1'), (6, 's6'), (10, 's12')]:
    d = pd.read_csv(f'{D}/{fn}.csv')
    cols = list(d.columns)
    em = d.iloc[:, 1].astype(str).str.strip().str.lower().replace(ALIAS)
    vas_c = [c for c in cols if c.startswith('From 0-100')][0]
    ki_c = [c for c in cols if c.startswith("Today's session")]
    col_c = [c for c in cols if c.startswith('Please evaluate the collaboration')]
    i_trust = cols.index([c for c in cols if c.startswith('You are comfortable showing')][0])
    tr_c = cols[i_trust:i_trust + 4]
    att_c = cols[i_trust + 4:i_trust + 19]
    assert len(ki_c) == 25 and len(col_c) == 7 and len(att_c) == 15, (fn, len(ki_c), len(col_c), len(att_c))
    neg = [c for c in att_c if c.startswith(('Transdisciplinary research interferes',
                                             'I tend to be more productive',
                                             'In a transdisciplinary research group, it takes'))]
    assert len(neg) == 3
    seen = set()
    for i in range(len(d)):
        e = em.iloc[i]
        if e not in set(roster.email):
            log.append((sess, e, 'not on roster -> dropped'))
            continue
        if e in seen:
            log.append((sess, e, 'duplicate submission -> kept first'))
            continue
        seen.add(e)
        row = d.iloc[i]
        vas, note = parse_vas(row[vas_c])
        if note:
            log.append((sess, e, f'VAS {note}: {str(row[vas_c])[:60]!r}'))
        ki = pd.to_numeric(row[ki_c], errors='coerce').astype(float)
        col = row[col_c].map(LIK5).astype(float)
        tr = pd.to_numeric(row[tr_c], errors='coerce').astype(float)
        att = pd.to_numeric(row[att_c], errors='coerce').astype(float).copy()
        raw_att = att.copy()
        att[neg] = 6 - att[neg]
        # straight-lining: identical answer on every 1-5 agree item, including the 3 negatively worded ones
        allvals = pd.concat([ki, tr, raw_att])
        straight = allvals.nunique() == 1
        if straight:
            log.append((sess, e, 'straight-lined (identical answer on all agree items incl. reversed)'))
        rec = dict(email=e, session=sess, VAS=vas, KI=ki.mean(), TTURC_collab=col.mean(),
                   TTURC_trust=tr.mean(), TTURC_TDI=att.mean(), TTURC_TDI12=att.drop(neg).mean(), straightline=straight)
        for j, c in enumerate(ki_c): rec[f'ki{j+1}'] = ki.iloc[j]
        for j, c in enumerate(col_c): rec[f'col{j+1}'] = col.iloc[j]
        for j, c in enumerate(tr_c): rec[f'tr{j+1}'] = tr.iloc[j]
        for j, c in enumerate(att_c): rec[f'att{j+1}'] = att.iloc[j]
        if sess == 10:
            bc = [c for c in cols if 'feedback groups' in c][0]
            rec['blind_guess'] = row[bc]
            rec['blind_reason'] = row[cols[cols.index(bc) + 1]]
            bfi_c = [c for c in cols if c.startswith('I see myself as someone who')]
            b = row[bfi_c].astype(str).str.extract(r'^(\d)')[0].astype(float).values
            # BFI-44 keys (John & Srivastava, 1999); R = reverse
            keys = {'Extraversion': [1, -6, 11, 16, -21, 26, -31, 36],
                    'Agreeableness': [-2, 7, -12, 17, 22, -27, 32, -37, 42],
                    'Conscientiousness': [3, -8, 13, -18, -23, 28, 33, 38, -43],
                    'Neuroticism': [4, -9, 14, 19, -24, 29, -34, 39],
                    'Openness': [5, 10, 15, 20, 25, 30, -35, 40, -41, 44]}
            for k, its in keys.items():
                rec['BFI_' + k] = np.mean([b[abs(x) - 1] if x > 0 else 6 - b[abs(x) - 1] for x in its])
        rows.append(rec)

long = pd.DataFrame(rows).merge(roster, on='email', how='left')
long.to_csv(f'{OUT}/questionnaires_long.csv', index=False)
roster.to_csv(f'{OUT}/participant_key.csv', index=False)
pd.DataFrame(log, columns=['session', 'email', 'action']).to_csv(f'{OUT}/cleaning_log.csv', index=False)
print(pd.DataFrame(log, columns=['session', 'email', 'action']).to_string())
print(long.groupby(['session', 'Track']).size().unstack())
