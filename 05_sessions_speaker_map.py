"""Map transcript speaker labels to participant IDs. Usage: python3 -I speaker_map.py <utterances.csv> <participant_key.csv> <outdir>"""
import sys, re
import pandas as pd
u = pd.read_csv(sys.argv[1]); key = pd.read_csv(sys.argv[2]); OUT = sys.argv[3]
from private_maps import load as _load_private
_P = _load_private()
# (group -> [(regex on lowercased label, pid)]); 'RES' = researcher (C.H.M.), 'UNK' = unidentified
RULES = {int(g): [tuple(r) for r in v] for g, v in _P['speaker_rules'].items()}
def m(row):
    s = row.speaker.lower()
    if 'unidentified' in s or 'unknown' in s: return 'UNK'
    for pat, pid in RULES[row.group]:
        if re.search(pat, s): return pid
    return 'UNMAPPED'
u['pid'] = u.apply(m, axis=1)
lab = u.groupby(['group', 'speaker', 'pid']).words.sum().reset_index()
lab['flag'] = ''
for f in _P['speaker_flags']:
    lab.loc[(lab.group == f['group']) & (lab.speaker == f['speaker']), 'flag'] = f['flag']
lab.to_csv(f'{OUT}/speaker_map.csv', index=False)
assert (u.pid != 'UNMAPPED').all(), u[u.pid == 'UNMAPPED'].speaker.unique()
u = u.merge(key[['pid', 'Name', 'Track', 'completer']], on='pid', how='left')
u.to_csv(f'{OUT}/session_utterances_mapped.csv', index=False)
# inventory: words by participant (excluding researcher) per file
inv = u[~u.pid.isin(['RES', 'UNK'])].groupby('file').agg(group=('group', 'first'), track=('Track', 'first'),
      speakers=('pid', 'nunique'), participant_words=('words', 'sum')).reset_index()
res = u[u.pid == 'RES'].groupby('file').words.sum().rename('researcher_words')
inv = inv.merge(res, on='file', how='left').fillna({'researcher_words': 0})
inv.to_csv(f'{OUT}/session_inventory.csv', index=False)
print(inv.to_string(index=False))
print('participants with any session speech:', u[~u.pid.isin(['RES','UNK'])].pid.nunique(), 'of', len(key))
