"""Project A, Supplementary S4: session-level language trajectories.

For each participant in each session: (1) semantic distance between their speech and the
centroid of the other group members' speech in that session (lower = closer to the group),
and (2) language style matching (LSM) between their function-word profile and the rest of
the group's (higher = more matched). Both are modelled across sessions by track.

Usage:
    python 03_session_trajectories.py --utterances session_utterances_mapped.csv --out OUTDIR [--embedder st|lsa]

--embedder st   sentence-transformers (all-mpnet-base-v2), as in the Methods. Needs internet the
                first time to download the model. Default when sentence-transformers is installed.
--embedder lsa  latent semantic analysis fitted on the study's own session transcripts
                (TF-IDF + truncated SVD, 100 dimensions). Runs offline.
"""
import argparse, re, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--utterances', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--embedder', choices=['st', 'lsa'], default=None)
ap.add_argument('--st-model', default='sentence-transformers/all-mpnet-base-v2')
ap.add_argument('--min-words', type=int, default=50)
args = ap.parse_args()

# ---------- 1. participant-session documents ----------
u = pd.read_csv(args.utterances)
u = u[~u.pid.isin(['RES', 'UNK'])].copy()          # exclude the researcher (C.H.M.) and unidentified speakers


def session_index(f):
    """Sessions 1-8 = feedback period. Anything after Session 8 is pooled as the final session (coded 10).
    Group 8's three Sept 29 catch-up meetings for Sessions 5-7 are pooled and coded 6."""
    g, s = re.match(r'G(\d)_S(.+)$', f).groups()
    if g == '8' and s.startswith(('05', '06')):
        return 6
    first = int(re.match(r'(\d+)', s).group(1))
    if '-' in s and first <= 8 and g != '8':        # combined files that start at or before Session 8 (G5 7-12, G7 8-12)
        return 10
    return first if first <= 8 else 10


u['sess'] = u.file.map(session_index)
docs = (u.groupby(['group', 'Track', 'sess', 'pid'])
          .agg(text=('text', lambda x: ' '.join(map(str, x))), words=('words', 'sum'), name=('Name', 'first'))
          .reset_index())
docs = docs[docs.words >= args.min_words].reset_index(drop=True)

# ---------- 2. embeddings ----------
emb_name = args.embedder
if emb_name is None:
    try:
        import sentence_transformers  # noqa: F401
        emb_name = 'st'
    except ImportError:
        emb_name = 'lsa'

if emb_name == 'st':
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.st_model)
    vecs = []
    for t in docs.text:
        sents = [s for s in re.split(r'(?<=[.!?])\s+', t) if len(s.split()) >= 3] or [t]
        e = model.encode(sents, normalize_embeddings=True, batch_size=64)
        vecs.append(e.mean(axis=0))
    V = np.vstack(vecs)
else:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    # fit the semantic space on ~150-word chunks of all session speech, then project each document
    chunks = []
    for t in docs.text:
        w = t.split()
        chunks += [' '.join(w[i:i + 150]) for i in range(0, len(w), 150)]
    tf = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=3, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]+\b")
    X = tf.fit_transform(chunks)
    svd = TruncatedSVD(n_components=100, random_state=1).fit(X)
    V = svd.transform(tf.transform(docs.text))
V = V / np.linalg.norm(V, axis=1, keepdims=True)

# ---------- 3. function-word profiles for LSM (9 LIWC-style categories; open word lists) ----------
FW = {
    'ppron': 'i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers herself they them their theirs themselves',
    'ipron': 'it its itself that this these those something anything everything nothing someone anyone everyone somebody anybody everybody what which who whom whose whatever whichever',
    'article': 'a an the',
    'conj': 'and but or nor so yet because although though while whereas if unless since whether',
    'prep': 'about above across after against along among around at before behind below beneath beside between beyond by down during except for from in inside into near of off on onto out outside over past through throughout to toward towards under underneath until up upon with within without',
    'auxverb': 'am is are was were be been being have has had having do does did will would shall should can could may might must',
    'adverb': 'very really just too quite also only even still already almost always often sometimes now then here there maybe perhaps',
    'negate': "no not never none neither n't cannot",
    'quant': 'all some many much more most few less least several any each every both enough lots little half',
}
FW = {k: set(v.split()) for k, v in FW.items()}


def fw_rates(text):
    toks = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    toks = [x for t in toks for x in ([t[:-3], "n't"] if t.endswith("n't") else [t])]
    n = max(len(toks), 1)
    return {k: 100 * sum(t in ws for t in toks) / n for k, ws in FW.items()}


R = pd.DataFrame([fw_rates(t) for t in docs.text])

# ---------- 4. distance to group and LSM, per participant-session ----------
dist, lsm, n_others = [], [], []
for i, row in docs.iterrows():
    others = docs.index[(docs.group == row.group) & (docs.sess == row.sess) & (docs.pid != row.pid)]
    n_others.append(len(others))
    if len(others) == 0:
        dist.append(np.nan); lsm.append(np.nan); continue
    c = V[others].mean(axis=0)
    dist.append(1 - V[i] @ c / np.linalg.norm(c))
    pg = R.loc[others].mean()
    pi = R.loc[i]
    lsm.append(float((1 - (pi - pg).abs() / (pi + pg + 0.0001)).mean()))
docs['distance'] = dist
docs['lsm'] = lsm
docs['n_others'] = n_others
docs['log_words'] = np.log(docs.words)
docs['trackA'] = (docs.Track == 'A').astype(int)
docs['embedder'] = emb_name
docs.drop(columns='text').to_csv(f'{args.out}/session_trajectories_data.csv', index=False)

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


# ---------- 5. models ----------
def fit(d, y, sessions):
    d = d[d.sess.isin(sessions)].dropna(subset=[y]).copy()
    d['s'] = d.sess - 1
    m = smf.mixedlm(f'{y} ~ s * trackA + log_words', d, groups=d.pid)
    r = None
    for meth in ('lbfgs', 'powell', 'nm'):
        try:
            r = m.fit(reml=True, method=meth, maxiter=5000); break
        except Exception:
            pass
    t = 's:trackA'; ci = r.conf_int().loc[t]
    return dict(n_pid=d.pid.nunique(), n_obs=len(d), slope_B=r.params['s'], slope_A=r.params['s'] + r.params[t],
                diff=r.params[t], lo=ci[0], hi=ci[1], p=r.pvalues[t],
                **time_effects(r, 's', t))  # per-session slope, tested: Track B, Track A, averaged


ALL = [1, 2, 3, 4, 5, 6, 7, 8, 10]
FB = [1, 2, 3, 4, 5, 6, 7, 8]
res = []
for y in ('distance', 'lsm'):
    for nm, d, ss in [('Sessions 1-8 + final', docs, ALL), ('Feedback period (1-8)', docs, FB),
                      ('Excluding Group 1', docs[docs.group != 1], ALL),
                      ('Excluding facilitators', docs[~docs.pid.isin(['P03', 'P05', 'P06', 'P09', 'P10', 'P16', 'P19', 'P20', 'P23'])], ALL)]:
        res.append(dict(outcome=y, analysis=nm, embedder=emb_name if y == 'distance' else 'function words', **fit(d, y, ss)))
R2 = pd.DataFrame(res)
R2.to_csv(f'{args.out}/session_trajectories_models.csv', index=False)
pd.set_option('display.width', 220)
print('embedder:', emb_name, '| participant-sessions:', len(docs), '| participants:', docs.pid.nunique())
print(R2.round(4).to_string(index=False))
print('\nTime effects (slope per session; A, B, all = averaged over tracks):')
print(R2[['outcome', 'analysis'] + [f'time_{x}{y}' for x in ('A', 'B', 'all') for y in ('', '_lo', '_hi', '_p')]].round(4).to_string(index=False))
