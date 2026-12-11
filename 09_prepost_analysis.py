"""Project A: pre/post monologue analyses (primary language outcome + S4 exploratory analyses).

Usage:
    python 09_prepost_analysis.py --monologues <folder of pre/post .txt> --out <out_dir> [--embedder st|lsa]

Reads (from --out, written by scripts 01 and 05):
    participant_key.csv, session_utterances_mapped.csv, questionnaires_long.csv
Reads (from --monologues): one .txt per participant and timepoint, named like "Firstname - Pre.txt"
    or "Firstname_pre.txt", in the transcription service's "Speaker 1 (00:01): text" format.
Writes to <out_dir>/prepost/:
    prepost_texts.csv, prepost_convergence.csv, prepost_models.csv, prepost_validity.csv,
    S4_session_specificity.csv, S4_*.csv
Writes to --fig-dir (default figures/): Fig5_prepost_convergence.png/.pdf
    (A: distance to groupmates, primary; B: pre/post language style matching, exploratory)

Methods (as in the manuscript):
  * Monologue = Speaker 1 only. Roster first and last names are removed from monologues and from session
    speech (de-identification), so a name alone cannot raise similarity.
  * Each text is split into sentences; each sentence is embedded (all-mpnet-base-v2) and L2-normalised;
    a text's vector is the mean of its sentence vectors.
  * PRIMARY (monologues only; the team's original plan): convergence = cosine distance between a participant's
    monologue and the centroid of the monologues of the other completers in their group, same timepoint.
    Needs at least 2 completers per group (Group 7 has 1 and is left out). Lower = closer.
  * Primary model: distance ~ time x track + (1 | participant), REML. Within-track change with Hedges' g.
  * Robustness: + group random intercept; excluding Group 1; monologues truncated to the shortest length.
  * S4 (planned alternative, uses session speech): own-group reference = all session speech of the participant's group (all transcribed sessions),
    excluding the participant's own speech and researcher/unidentified speech.
  * Own-group specificity = cos(monologue, own-group reference) - cos(monologue, comparison), where the
    comparison is the other group on the same topic (End of Life, EcoMed) or the mean similarity to all other
    groups (Human Potential, Non-human).
    The same model and robustness checks are run for this score and reported in S4.
"""
import argparse, glob, os, re, warnings
from itertools import combinations
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--monologues', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--embedder', default='st', choices=['st', 'lsa'])
ap.add_argument('--st-model', default='sentence-transformers/all-mpnet-base-v2')
ap.add_argument('--concept-min-members', type=int, default=2)
ap.add_argument('--fig-dir', default='figures', help='where Figure 5 is saved (tables go to <out>/prepost)')
A = ap.parse_args()
OUT = os.path.join(A.out, 'prepost'); os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. monologues
key = pd.read_csv(f'{A.out}/participant_key.csv')
from private_maps import load as _load_private
_P = _load_private()
ALIAS = _P['monologue_name_alias']   # nicknames and misspellings in monologue file names -> roster first name
key['first'] = key.Name.str.split().str[0].str.lower()

rows = []
for f in sorted(glob.glob(os.path.join(A.monologues, '**', '*.txt'), recursive=True)):
    m = re.match(r'^(.*?)\s*[-_]\s*(pre|post)\.txt$', os.path.basename(f), re.I)
    if not m: continue
    nm = ALIAS.get(m.group(1).strip().lower(), m.group(1).strip().lower())
    hit = key[key['first'] == nm]
    if len(hit) > 1: hit = hit[hit.completer]
    if len(hit) != 1: raise SystemExit(f'cannot match {f} to one roster entry')
    raw = open(f, encoding='utf-8-sig').read()
    turns = re.findall(r'^\s*(Speaker \d+)\s*\((?:\d{1,2}:)?\d{1,2}:\d{2}\)\s*:\s*(.*?)(?=^\s*Speaker \d+\s*\(|\Z)', raw, re.M | re.S)
    keep = [t for s, t in turns if s == 'Speaker 1'] if turns else [raw]
    rows.append(dict(pid=hit.pid.iloc[0], Group=int(hit.Group.iloc[0]), Track=hit.Track.iloc[0], Topic=hit.Topic.iloc[0],
                     phase=m.group(2).lower(), turns_dropped=len(turns) - len(keep), text=re.sub(r'\s+', ' ', ' '.join(keep)).strip()))
if not rows:
    seen = glob.glob(os.path.join(A.monologues, '**', '*'), recursive=True)[:10]
    raise SystemExit(f'No transcripts named like "Name - Pre.txt" were found in {os.path.abspath(A.monologues)!r}. '
                     f'Files seen there: {seen or "none (folder missing or empty)"}')
pp = pd.DataFrame(rows)
if pp.duplicated(['pid', 'phase']).any(): raise SystemExit('duplicate pid/phase files: ' + str(pp[pp.duplicated(['pid', 'phase'], keep=False)]))
pp = pp[pp.groupby('pid').phase.transform('nunique') == 2].reset_index(drop=True)   # completers with both recordings

# de-identification: remove roster first and last names (3+ letters) from all texts
NAMES = sorted({w.lower() for n in key.Name.dropna() for w in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", n)}, key=len, reverse=True)
# misspellings and short forms of participants', facilitators' and the researcher's names found in the transcripts
EXTRA_NAMES = _P['extra_names']
NAMES = sorted(set(NAMES) | set(EXTRA_NAMES), key=len, reverse=True)
NAME_RE = re.compile(r'\b(?:' + '|'.join(re.escape(n).replace(r'\ ', r'\s+') for n in NAMES) + r')\b', re.I)
deid = lambda s: re.sub(r'\s+', ' ', NAME_RE.sub(' ', str(s))).strip()
pp['text'] = pp.text.map(deid)
WORD = re.compile(r"[A-Za-z']+")
pp['words'] = pp.text.map(lambda s: len(WORD.findall(s)))
split = lambda s: [x.strip() for x in re.split(r'(?<=[.!?])\s+', s) if len(WORD.findall(x)) >= 3]
pp['sents'] = pp.text.map(split)
pp.drop(columns='sents').to_csv(f'{OUT}/prepost_texts.csv', index=False)
print(f'monologues: {len(pp)} files, {pp.pid.nunique()} participants', pp.drop_duplicates('pid').Track.value_counts().to_dict())

# ---------------------------------------------------------------- 2. session speech (references)
ut = pd.read_csv(f'{A.out}/session_utterances_mapped.csv')
ut = ut[ut.pid.notna() & ut.pid.str.match(r'^P\d+$')].copy()                       # drops researcher (RES) and unidentified
ut['text'] = ut.text.map(deid)
ut['sents'] = ut.text.map(lambda s: split(s) or ([s] if len(WORD.findall(s)) >= 3 else []))
us = ut[['group', 'pid', 'sents']].explode('sents').dropna().rename(columns={'sents': 'sent', 'group': 'Group'})
us['Group'] = us.Group.astype(int)

# ---------------------------------------------------------------- 3. embeddings
if A.embedder == 'st':
    from sentence_transformers import SentenceTransformer
    ST = SentenceTransformer(A.st_model, device='cpu')
    def embed(sents): return ST.encode(list(sents), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
else:   # offline fallback: LSA on all sentences
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    corpus = list(us.sent) + [s for x in pp.sents for s in x]
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words='english').fit(corpus)
    svd = TruncatedSVD(100, random_state=1).fit(vec.transform(corpus))
    def embed(sents):
        v = svd.transform(vec.transform(list(sents))); return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
unit = lambda v: v / np.linalg.norm(v)
cos = lambda a, b: float(unit(a) @ unit(b))

print('embedding session sentences:', len(us))
U = embed(us.sent)
GROUPS = sorted(us.Group.unique())
g_sum = {g: U[(us.Group == g).values].sum(0) for g in GROUPS}
g_n = {g: int((us.Group == g).sum()) for g in GROUPS}
own_sum = us.assign(i=range(len(us))).groupby(['Group', 'pid']).i.apply(list)


def group_ref(g, exclude=None):
    s, n = g_sum[g].copy(), g_n[g]
    if exclude is not None and (g, exclude) in own_sum.index:
        idx = own_sum[(g, exclude)]; s -= U[idx].sum(0); n -= len(idx)
    return s / n


topic = key.drop_duplicates('Group').set_index('Group').Topic.to_dict()
SAME_TOPIC_PAIR = {'End of Life', 'EcoMed'}


def specificity(vec, pid, g):
    own = cos(vec, group_ref(g, exclude=pid))
    others = [h for h in GROUPS if h != g]
    comp = [h for h in others if topic[h] == topic[g]] if topic[g] in SAME_TOPIC_PAIR else others
    other = float(np.mean([cos(vec, group_ref(h)) for h in comp]))
    return own, other, own - other, comp


def monologue_vecs(texts):
    return [unit(embed(split(t)).mean(0)) for t in texts]


pp['vec'] = monologue_vecs(pp.text)
NTRUNC = int(pp.words.min())
truncate = lambda s, n: ' '.join(s.split()[:n])
pp['vec_trunc'] = monologue_vecs(pp.text.map(lambda s: truncate(s, NTRUNC)))

# check: each own-group reference, rebuilt directly from the other members' sentences, matches (no own speech in it)
for pid, g in pp[['pid', 'Group']].drop_duplicates().itertuples(index=False):
    direct = U[((us.Group == g) & (us.pid != pid)).values].mean(0)
    assert np.allclose(direct, group_ref(g, exclude=pid), atol=1e-6), f'own speech leaked into reference for {pid}'
print('check passed: no participant\'s own speech is in their own-group reference')
rec = []
for _, r in pp.iterrows():
    o, x, s, comp = specificity(r.vec, r.pid, r.Group)
    ot, xt, stt, _ = specificity(r.vec_trunc, r.pid, r.Group)
    rec.append(dict(pid=r.pid, Group=r.Group, Track=r.Track, Topic=r.Topic, phase=r.phase, words=r.words,
                    sim_own=o, sim_other=x, specificity=s, specificity_trunc=stt, comparison_groups=' '.join(map(str, comp)),
                    own_speech_sentences_removed=len(own_sum.get((r.Group, r.pid), []))))
SP = pd.DataFrame(rec)
SP.to_csv(f'{OUT}/S4_session_specificity.csv', index=False)

# ---------------------------------------------------------------- 4. primary model + robustness


def mixed(df, y, group_re=False):
    d = df.assign(post=(df.phase == 'post').astype(int), trackA=(df.Track == 'A').astype(int))
    for meth in ('lbfgs', 'powell', 'nm'):
        try:
            if group_re:
                m = smf.mixedlm(f'{y} ~ post * trackA', d, groups=d.Group, re_formula='1',
                                vc_formula={'pid': '0 + C(pid)'}).fit(reml=True, method=meth)
            else:
                m = smf.mixedlm(f'{y} ~ post * trackA', d, groups=d.pid).fit(reml=True, method=meth)
            return m
        except Exception:
            continue
    raise RuntimeError('model did not converge')


def contrast(r, weights):
    """Wald estimate, 95% CI and two-sided p for a weighted sum of fixed effects (same z test mixedlm reports)."""
    from scipy.stats import norm
    fe = r.fe_params
    w = np.array([weights.get(k, 0.0) for k in fe.index])
    est = float(w @ fe.values)
    se = float(np.sqrt(w @ r.cov_params().loc[fe.index, fe.index].values @ w))
    return est, est - 1.96 * se, est + 1.96 * se, float(2 * norm.sf(abs(est / se)))


def time_effects(r, time_term, inter_term, prefix=''):
    """Change over time within Track B (reference), within Track A, and averaged over the two tracks
    (equal weights, equivalent to coding track -1/2, +1/2)."""
    out = {}
    for lab, w in (('B', {time_term: 1}), ('A', {time_term: 1, inter_term: 1}), ('all', {time_term: 1, inter_term: 0.5})):
        e, lo, hi, p = contrast(r, w)
        out.update({f'{prefix}time_{lab}': e, f'{prefix}time_{lab}_lo': lo, f'{prefix}time_{lab}_hi': hi, f'{prefix}time_{lab}_p': p})
    return out


def hedges_g(ch):
    n = len(ch); d = ch.mean() / ch.std(ddof=1)
    return d * (1 - 3 / (4 * (n - 1) - 1))


def summarise(df, y, label, group_re=False):
    m = mixed(df, y, group_re)
    ci = m.conf_int().loc['post:trackA']
    ch = df.pivot_table(index=['pid', 'Track'], columns='phase', values=y).dropna().eval('post - pre')
    out = dict(analysis=label, outcome=y, n_A=int((ch.index.get_level_values('Track') == 'A').sum()),
               n_B=int((ch.index.get_level_values('Track') == 'B').sum()),
               diff_AminusB=m.params['post:trackA'], ci_lo=ci[0], ci_hi=ci[1], p=m.pvalues['post:trackA'],
               group_variance=float(m.cov_re.iloc[0, 0]) if group_re else np.nan,
               **time_effects(m, 'post', 'post:trackA'))  # pre-to-post change, tested: Track B, Track A, averaged
    for t in ('A', 'B'):
        c = ch.xs(t, level='Track')
        out[f'change_{t}'] = c.mean(); out[f'sem_change_{t}'] = c.std(ddof=1) / np.sqrt(len(c)); out[f'hedges_g_{t}'] = hedges_g(c)
    return out


# PRIMARY: convergence toward groupmates, monologues only
cent = []
for (g, ph), d in pp.groupby(['Group', 'phase']):
    if len(d) < 2: continue
    for i, r in d.iterrows():
        oth = d.drop(i)
        cent.append(dict(pid=r.pid, Group=g, Track=r.Track, Topic=r.Topic, phase=ph, n_others=len(oth), words=r.words,
                         distance=1 - cos(r.vec, np.stack(oth.vec).mean(0)),
                         distance_trunc=1 - cos(r.vec_trunc, np.stack(oth.vec_trunc).mean(0))))
CE = pd.DataFrame(cent)
CE.to_csv(f'{OUT}/prepost_convergence.csv', index=False)
print('groups in the primary analysis:', sorted(CE.Group.unique()), '| participants:', CE.drop_duplicates('pid').Track.value_counts().to_dict())

MOD = pd.DataFrame([
    summarise(CE, 'distance', 'primary'),
    summarise(CE, 'distance', 'group random intercept', group_re=True),
    summarise(CE[CE.Group != 1], 'distance', 'excluding Group 1'),
    summarise(CE, 'distance_trunc', f'truncated to {NTRUNC} words'),
])
MOD.to_csv(f'{OUT}/prepost_models.csv', index=False)
print(MOD[['analysis', 'n_A', 'n_B', 'change_A', 'change_B', 'diff_AminusB', 'ci_lo', 'ci_hi', 'p', 'hedges_g_A', 'hedges_g_B']].round(4).to_string(index=False))
print(CE.groupby(['Track', 'phase']).distance.agg(['mean', 'sem', 'count']).round(4))
TCOLS = [f'time_{x}{y}' for x in ('A', 'B', 'all') for y in ('', '_lo', '_hi', '_p')]
print('\nTime effects, pre to post (A, B, all = averaged over tracks):')
print(MOD[['analysis'] + TCOLS].round(4).to_string(index=False))

# S4: session-referenced own-group specificity (planned alternative)
S4_SPEC = pd.DataFrame([
    summarise(SP, 'specificity', 'S4 session-referenced specificity'),
    summarise(SP, 'specificity', 'S4 session-referenced specificity, group random intercept', group_re=True),
    summarise(SP[SP.Group != 1], 'specificity', 'S4 session-referenced specificity, excluding Group 1'),
    summarise(SP, 'specificity_trunc', f'S4 session-referenced specificity, truncated to {NTRUNC} words'),
])

# convergent validity: change in distance vs change in shared-understanding rating (Session 1 to 10)
q = pd.read_csv(f'{A.out}/questionnaires_long.csv')
if 'pid' not in q.columns: q = q.merge(key[['pid', 'email']], on='email', how='left')
vas = q.pivot_table(index='pid', columns='session', values='VAS')
dvas = (vas.get(10) - vas.get(1)).dropna().rename('vas_change')
dconv = CE.pivot_table(index='pid', columns='phase', values='distance').eval('post - pre').rename('distance_change')
V = pd.concat([dconv, dvas], axis=1).dropna()
rho, prho = stats.spearmanr(V.distance_change, V.vas_change) if len(V) > 2 else (np.nan, np.nan)
pd.DataFrame([dict(measure='distance change vs VAS change', n=len(V), spearman_rho=rho, p=prho)]).to_csv(f'{OUT}/prepost_validity.csv', index=False)
print(f'validity (distance change vs VAS change; negative = convergence goes with higher rated understanding): n = {len(V)}, rho = {rho:.3f}, p = {prho:.3f}')

# ---------------------------------------------------------------- 6. S4: style matching and word categories
FW = {'ppron': 'i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers herself they them their theirs themselves',
      'ipron': 'it its itself that this these those something anything everything nothing someone anyone everyone somebody anybody everybody what which who whom whose whatever whichever',
      'article': 'a an the', 'conj': 'and but or nor so yet because although though while whereas if unless since whether',
      'prep': 'about above across after against along among around at before behind below beneath beside between beyond by down during except for from in inside into near of off on onto out outside over past through throughout to toward towards under underneath until up upon with within without',
      'auxverb': 'am is are was were be been being have has had having do does did will would shall should can could may might must',
      'adverb': 'very really just too quite also only even still already almost always often sometimes now then here there maybe perhaps',
      'negate': "no not never none neither n't cannot", 'quant': 'all some many much more most few less least several any each every both enough lots little half'}
FW = {k: set(v.split()) for k, v in FW.items()}


def toks(text):
    t = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    return [x for w in t for x in ([w[:-3], "n't"] if w.endswith("n't") else [w])]


def fw_rates(text):
    t = toks(text); n = max(len(t), 1)
    return {k: 100 * sum(w in ws for w in t) / n for k, ws in FW.items()}


def lsm(a, b): return float(np.mean([1 - abs(a[k] - b[k]) / (a[k] + b[k] + 1e-4) for k in FW]))


L = []
for _, r in pp.iterrows():
    oth = pp[(pp.Group == r.Group) & (pp.phase == r.phase) & (pp.pid != r.pid)]
    if len(oth): L.append(dict(pid=r.pid, Group=r.Group, Track=r.Track, phase=r.phase, n_others=len(oth),
                               lsm=lsm(fw_rates(r.text), fw_rates(' '.join(oth.text)))))
L = pd.DataFrame(L)
CERT = set('always never certainly definitely absolutely clearly obviously undoubtedly completely totally exactly sure certain indeed truly fundamentally'.split())
TENT = set('maybe perhaps possibly probably might may seem seems seemed seemingly guess unsure uncertain somewhat apparently wonder'.split())
WE = set('we us our ours ourselves'.split())


def cats(text):
    t = toks(text); n = len(t); s = ' '.join(t)
    return dict(certainty=100 * sum(w in CERT for w in t) / n,
                tentative=100 * (sum(w in TENT for w in t) + len(re.findall(r'\b(?:sort|kind) of\b', s))) / n,
                we=100 * sum(w in WE for w in t) / n)


C = pd.concat([pp[['pid', 'Group', 'Track', 'phase']], pd.DataFrame([cats(x) for x in pp.text])], axis=1)
S4 = pd.DataFrame(S4_SPEC.to_dict('records') + [summarise(L, 'lsm', 'S4 style matching')] + [summarise(C, y, 'S4 word category') for y in ('certainty', 'tentative', 'we')])
L.to_csv(f'{OUT}/S4_lsm.csv', index=False); C.to_csv(f'{OUT}/S4_word_categories.csv', index=False)

# ---------------------------------------------------------------- 7. S4: concept-level alignment (term-in-context embeddings)
if A.embedder == 'st':
    import torch
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    tok, mdl = ST[0].tokenizer, ST[0].auto_model.eval()
    STOP = set(ENGLISH_STOP_WORDS) | {'like', 'just', 'really', 'think', 'know', 'okay', 'yeah', 'thing', 'things', 'kind', 'sort',
                                      'going', 'want', 'maybe', 'actually', 'lot', 'way', 'say', 'said', 'mean', 'also', 'something'}
    content = lambda s: {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) >= 4 and w not in STOP}

    def term_vec(sents, term):
        vs = []
        for s in sents:
            for mm in re.finditer(rf'\b{term}\b', s, re.I):
                enc = tok(s, return_offsets_mapping=True, return_tensors='pt', truncation=True, max_length=384)
                off = enc.pop('offset_mapping')[0]
                with torch.no_grad(): h = mdl(**enc).last_hidden_state[0]
                sel = [(a < mm.end() and b > mm.start() and b > a) for a, b in off.tolist()]
                if any(sel): vs.append(h[torch.tensor(sel)].mean(0).numpy())
        return unit(np.mean(vs, 0)) if vs else None

    CA = []
    for g, d in pp.groupby('Group'):
        used = {(r.pid, r.phase): content(r.text) for _, r in d.iterrows()}
        both = {p: used.get((p, 'pre'), set()) & used.get((p, 'post'), set()) for p in d.pid.unique()}
        terms = {t for p in both for t in both[p] if sum(t in both[q] for q in both) >= A.concept_min_members}
        for t in sorted(terms):
            members = [p for p in both if t in both[p]]
            for ph in ('pre', 'post'):
                vecs = [term_vec(d[(d.pid == p) & (d.phase == ph)].sents.iloc[0], t) for p in members]
                vecs = [v for v in vecs if v is not None]
                if len(vecs) < 2: continue
                disp = np.mean([1 - float(a @ b) for a, b in combinations(vecs, 2)])
                CA.append(dict(Group=g, Track=d.Track.iloc[0], term=t, phase=ph, n_members=len(vecs), dispersion=disp))
    CA = pd.DataFrame(CA)
    CA.to_csv(f'{OUT}/S4_concept_alignment_terms.csv', index=False)
    ch = CA.pivot_table(index=['Group', 'Track', 'term'], columns='phase', values='dispersion').dropna().eval('post - pre').rename('change').reset_index()
    mca = smf.mixedlm('change ~ trackA', ch.assign(trackA=(ch.Track == 'A').astype(int)), groups=ch.Group).fit(reml=True)
    S4 = pd.concat([S4, pd.DataFrame([dict(analysis='S4 concept alignment', outcome='term dispersion change (post - pre)',
                    n_A=int((ch.Track == 'A').sum()), n_B=int((ch.Track == 'B').sum()),
                    change_A=ch[ch.Track == 'A'].change.mean(), change_B=ch[ch.Track == 'B'].change.mean(),
                    diff_AminusB=mca.params['trackA'], ci_lo=mca.conf_int().loc['trackA', 0], ci_hi=mca.conf_int().loc['trackA', 1],
                    p=mca.pvalues['trackA'])])], ignore_index=True)
    print('concept alignment terms per group:', ch.groupby('Group').size().to_dict())
S4.to_csv(f'{OUT}/S4_models.csv', index=False)
print(S4[['analysis', 'outcome', 'n_A', 'n_B', 'change_A', 'change_B', 'diff_AminusB', 'ci_lo', 'ci_hi', 'p']].round(4).to_string(index=False))

# ---------------------------------------------------------------- 8. Figure 5 (murrayfigs house style)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import murrayfigs as mf

mf.use(strict=False)
# Methods: Fig5_prepost_convergence.png
# 1. Participants who recorded both monologues (pre, before Session 1; post, after Session 10) and had at least one
#    groupmate who also recorded both; Group 7 (manuscript Group 3) had none and is left out.
# 2. A: distance to groupmates = cosine distance between a participant's monologue embedding (mean of all-mpnet-base-v2
#    sentence embeddings) and the mean of the other such groupmates' monologue embeddings, same timepoint.
# 3. B (exploratory): language style matching between a participant's monologue and the pooled monologues of the same
#    groupmates, averaged over nine function-word categories from open word lists.
# 4. Points are track means at each timepoint; error bars are the standard error of the mean across participants.
# 5. Track differences in pre-to-post change were tested with time x track mixed models (random intercept for participant).
fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.4))
PANELS = [(CE, 'distance', 'Distance to groupmates\n(cosine distance; lower = closer)', 'Convergence with groupmates'),
          (L, 'lsm', 'Language style matching\n(higher = more similar style)', 'Style matching with groupmates')]
for ax, (D, col, ylab, title) in zip(axs, PANELS):
    tops, lows = [], []
    for k, (t, off) in zip((3, 0), (('A', -0.06), ('B', 0.06))):
        s = D[D.Track == t].groupby('phase')[col]
        mean, sem = s.mean().reindex(['pre', 'post']), s.sem().reindex(['pre', 'post'])
        tops.append((mean + sem).max()); lows.append((mean - sem).min())
        ax.errorbar(np.arange(2) + off, mean.values, yerr=sem.values,
                    **mf.errorbar(k, label='Track A (gap feedback)' if t == 'A' else 'Track B (sham)'))
    if col == 'distance':
        top = np.ceil(max(tops) * 1.15 / 0.05) * 0.05
        ax.set_ylim(0, top); ax.set_yticks(np.arange(0, top + 1e-9, 0.05))
    else:
        lo = np.floor(min(lows) / 0.05) * 0.05; hi = min(1.0, np.ceil(max(tops) / 0.05) * 0.05)
        ax.set_ylim(lo, hi); ax.set_yticks(np.arange(lo, hi + 1e-9, 0.05))
    ax.set_xticks([0, 1], ['Pre', 'Post']); ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(ylab); ax.set_title(title)
mf.panel_labels(axs)
fig.tight_layout(w_pad=3)
mf.fig_label(fig, 'Fig. 5', y=1.02)
mf.legend_below(fig, axs[0], ncol=2)
os.makedirs(A.fig_dir, exist_ok=True)
mf.save(fig, f'{A.fig_dir}/Fig5_prepost_convergence')
print(f'saved {A.fig_dir}/Fig5_prepost_convergence (.png, .pdf); fonts:', mf.pdf_fonts(f'{A.fig_dir}/Fig5_prepost_convergence.pdf'))
