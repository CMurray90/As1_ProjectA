"""Parse session transcripts into utterances. Usage: python3 -I parse_sessions.py <sess_dir> <out_csv>"""
import re, sys, glob, os
import pandas as pd, docx
from private_maps import load as _load_private
SYSTEM_LINES = tuple(_load_private()['transcript_system_lines'])   # Teams start/stop notices to skip
D, OUT = sys.argv[1], sys.argv[2]
A = re.compile(r'^\s*\**([^():\n]{1,60}?)\**\s*\((\d{1,2}:\d{2}(?::\d{2})?)\)\s*(?::|-|–)\s*(.*)$')
T = re.compile(r'^(.{2,60}?)\s{2,}(\d{1,2}:\d{2}(?::\d{2})?)\s*$')
rows, unparsed = [], {}
def add(fn, spk, ts, txt):
    g, s = re.match(r'G(\d)_S([\d-]+)', fn).groups()
    rows.append(dict(file=fn, group=int(g), session=s, speaker=spk.strip(), ts=ts, text=txt.strip()))
for p in sorted(glob.glob(f'{D}/G*_S*.txt')):
    fn = os.path.basename(p)[:-4]
    lines = open(p, encoding='utf-8-sig').read().splitlines()
    bad = 0
    for ln in lines:
        m = A.match(ln)
        if m: add(fn, m.group(1), m.group(2), m.group(3))
        elif ln.strip() and rows and rows[-1]['file'] == fn: rows[-1]['text'] += ' ' + ln.strip(); bad += 1
        elif ln.strip(): bad += 1
    unparsed[fn] = bad
# Group 8 Teams transcripts for sessions 5-7 (three small Sept 29 meetings)
for f, lab in [('G8_DataCollection_S05', 'G8_S05a'), ('G8_DataCollection_S06-07', 'G8_S06-07a'), ('G8_S05-07_teams', 'G8_S05-07b')]:
    lines = '\n'.join(x.text for x in docx.Document(f'{D}/g8docx/{f}.docx').paragraphs).splitlines()
    cur = None
    for x in lines:
        m = T.match(x)
        if m: cur = True; add(lab, m.group(1), m.group(2), ''); continue
        if cur and x.strip() and not x.startswith(SYSTEM_LINES):
            rows[-1]['text'] += ' ' + x.strip()
df = pd.DataFrame(rows)
df['words'] = df.text.str.split().str.len()
df.to_csv(OUT, index=False)
print('lines not matching speaker pattern (continuations/preamble):', {k: v for k, v in unparsed.items() if v})
s = df.groupby('file').agg(utts=('text', 'size'), words=('words', 'sum'), speakers=('speaker', lambda x: '; '.join(f"{k}({v})" for k, v in x.value_counts().items())))
import pandas as pd; pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 200)
print(s.to_string())
