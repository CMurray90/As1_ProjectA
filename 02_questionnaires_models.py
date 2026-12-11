"""Mixed models: score ~ session x track + (1 | participant). Usage: python3 -I models.py <out_dir>"""
import sys, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore')
OUT = sys.argv[1]
d = pd.read_csv(f'{OUT}/questionnaires_long.csv')
d['sess'] = pd.Categorical(d.session, [1, 6, 10])
d['trackA'] = (d.Track == 'A').astype(int)
OUTC = {'VAS': 'VAS shared understanding (0-100)', 'KI': 'Knowledge Integration (Lux; 1-5)',
        'TTURC_collab': 'TTURC collaboration satisfaction (1-5)', 'TTURC_trust': 'TTURC trust & respect (1-5)',
        'TTURC_TDI': 'TTURC transdisciplinary integration, 15 items (1-5)',
        'TTURC_TDI12': 'TTURC transdisciplinary integration, 12 items without negatively worded items (1-5)'}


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


def alpha(df):
    df = df.dropna()
    k = df.shape[1]
    return k / (k - 1) * (1 - df.var(ddof=1).sum() / df.sum(axis=1).var(ddof=1)) if len(df) > 2 else np.nan


def fit(data, y, groupre=False):
    dd = data.dropna(subset=[y])
    f = f'{y} ~ C(sess, Treatment(1)) * trackA'
    if groupre:  # participants nested in groups
        m = smf.mixedlm(f, dd, groups=dd.Group, re_formula='1', vc_formula={'pid': '0 + C(pid)'})
    else:
        m = smf.mixedlm(f, dd, groups=dd.pid)
    r = None
    for meth in ('lbfgs', 'powell', 'nm'):
        try:
            r = m.fit(reml=True, method=meth, maxiter=5000); break
        except Exception:
            continue
    if r is None:
        raise RuntimeError('no convergence')
    term = 'C(sess, Treatment(1))[T.10]:trackA'
    ci = r.conf_int().loc[term]
    sd1 = dd[dd.session == 1][y].std()
    # model-implied means
    means = {}
    for tA in (0, 1):
        for s in (1, 6, 10):
            b = r.params
            v = b['Intercept'] + b.get(f'C(sess, Treatment(1))[T.{s}]', 0) * (s != 1) + b['trackA'] * tA \
                + b.get(f'C(sess, Treatment(1))[T.{s}]:trackA', 0) * (s != 1) * tA
            means[f'{"A" if tA else "B"}{s}'] = v
    return dict(n_obs=len(dd), n_pid=dd.pid.nunique(), est=r.params[term], lo=ci[0], hi=ci[1],
                p=r.pvalues[term], d=r.params[term] / sd1,
                chgA=means['A10'] - means['A1'], chgB=means['B10'] - means['B1'], **means,
                # Session 1 to Session 10 change, tested: within each track and averaged over tracks
                **time_effects(r, 'C(sess, Treatment(1))[T.10]', term),
                # Session 1 to Session 6, for completeness
                **time_effects(r, 'C(sess, Treatment(1))[T.6]', 'C(sess, Treatment(1))[T.6]:trackA', prefix='s6_'))


res = []
sets = {'All with any data': d,
        'Excluding Group 1': d[d.Group != 1],
        'Excluding straight-liner': d[~d.straightline],
        'Completers only (16)': d[d.completer]}
for y in OUTC:
    for nm, dat in sets.items():
        try:
            res.append(dict(outcome=y, analysis=nm, **fit(dat, y)))
        except Exception as e:
            res.append(dict(outcome=y, analysis=nm, note=str(e)[:60]))
    try:
        res.append(dict(outcome=y, analysis='+ group random intercept', **fit(d, y, groupre=True)))
    except Exception as e:
        res.append(dict(outcome=y, analysis='+ group random intercept', est=np.nan, note=str(e)[:60]))
R = pd.DataFrame(res)
R.to_csv(f'{OUT}/lmm_results.csv', index=False)
pd.set_option('display.width', 250)
print(R[['outcome', 'analysis', 'n_pid', 'n_obs', 'chgA', 'chgB', 'est', 'lo', 'hi', 'p', 'd']].round(2).to_string())
print('\nTime effects, Session 1 to 10 (A = Track A, B = Track B, all = averaged over tracks):')
TCOLS = [f'time_{t}{x}' for t in ('A', 'B', 'all') for x in ('', '_lo', '_hi', '_p')]
print(R[['outcome', 'analysis'] + TCOLS].round(3).to_string())

# reliability
al = []
for s in (1, 6, 10):
    x = d[d.session == s]
    for nm, pre, k in [('KI', 'ki', 25), ('TTURC_collab', 'col', 7), ('TTURC_trust', 'tr', 4), ('TTURC_TDI', 'att', 15)]:
        al.append(dict(session=s, scale=nm, alpha=alpha(x[[f'{pre}{i}' for i in range(1, k + 1)]]), n=len(x)))
A = pd.DataFrame(al).pivot(index='scale', columns='session', values='alpha').round(2)
A.to_csv(f'{OUT}/alpha.csv'); print(A)

# descriptives
desc = d.groupby(['Track', 'session'])[list(OUTC)].agg(['count', 'mean', 'std']).round(2)
desc.to_csv(f'{OUT}/descriptives.csv'); print(desc.T.to_string())

# blinding
b = d[d.session == 10].copy()
b['guess'] = b.blind_guess.str.extract(r'^([ABC])')[0].map({'A': 'Experimental', 'B': 'Control', 'C': 'Not sure'})
ct = pd.crosstab(b.Track.map({'A': 'Track A (experimental)', 'B': 'Track B (sham)'}), b.guess)
ct.to_csv(f'{OUT}/blinding.csv'); print(ct)
b[['pid', 'Track', 'guess', 'blind_reason']].dropna(subset=['blind_reason']).to_csv(f'{OUT}/blinding_reasons.csv', index=False)
from scipy.stats import fisher_exact
correct = (b.Track.eq('A') & b.guess.eq('Experimental')) | (b.Track.eq('B') & b.guess.eq('Control'))
print('correct', correct.sum(), 'of', len(b))
# BFI
bfi = b.groupby('Track')[[c for c in b.columns if c.startswith('BFI_')]].agg(['mean', 'std']).round(2)
bfi.to_csv(f'{OUT}/bfi.csv'); print(bfi.T)
