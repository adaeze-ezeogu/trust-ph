"""Component 2: joint scoring of synthetic-data usefulness and disclosure risk.

The generator is a class-conditional Gaussian copula. It has NO formal
differential-privacy guarantee, which is why the empirical attack is run.
A deliberately leaky generator is the positive control: if the attack cannot
flag it, a low score for the real generator means nothing.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


def copula(X, y, seed, n=None):
    r = np.random.default_rng(seed)
    n = n or len(X)
    parts, ys = [], []
    for c in (0, 1):
        A = X[y.to_numpy() == c].reset_index(drop=True)
        nc = int(round(n * (y == c).mean()))
        F = A.fillna(A.median()).to_numpy(float)
        Z = np.column_stack([norm.ppf((rankdata(F[:, j] + r.uniform(0, 1e-6, len(F)), method="ordinal") - .5) / len(F))
                             for j in range(F.shape[1])])
        S = np.corrcoef(Z, rowvar=False)
        S = np.nan_to_num(S) + 1e-3 * np.eye(len(S))
        U = norm.cdf(r.multivariate_normal(np.zeros(len(S)), S, nc, method="eigh") / np.sqrt(np.diag(S)))
        cols = {}
        for j, name in enumerate(A.columns):
            v = np.sort(F[:, j])
            whole = np.allclose(v, np.round(v))
            q = np.quantile(v, U[:, j], method="nearest" if whole else "linear")
            miss = r.random(nc) < A[name].isna().mean()
            cols[name] = np.where(miss, np.nan, q)
        parts.append(pd.DataFrame(cols))
        ys.append(np.full(nc, c))
    Xs = pd.concat(parts, ignore_index=True)
    ys = pd.Series(np.concatenate(ys))
    o = r.permutation(len(Xs))
    return Xs.iloc[o].reset_index(drop=True), ys.iloc[o].reset_index(drop=True)


def leaky(X, y, seed):
    """Positive control: real rows with 1% noise. Never use this to share data."""
    r = np.random.default_rng(seed)
    return X + r.normal(0, 1, X.shape) * X.std().to_numpy() * 0.01, y.reset_index(drop=True)


def membership(members, nonmembers, synth):
    """Distance-to-closest-record attack. AUC 0.5 = attacker is guessing."""
    med, sd = members.median(), members.std().replace(0, 1)
    f = lambda d: ((d.fillna(med) - med) / sd).to_numpy(float)
    nn = NearestNeighbors(n_neighbors=1).fit(f(synth))
    dm, dn = nn.kneighbors(f(members))[0][:, 0], nn.kneighbors(f(nonmembers))[0][:, 0]
    lab = np.r_[np.ones(len(dm)), np.zeros(len(dn))]
    s = -np.r_[dm, dn]
    auc = roc_auc_score(lab, s)
    # true-positive rate when only 1% of non-members are wrongly accused
    t = np.quantile(-dn, 0.99)
    return {"auc": float(auc), "tpr_at_1pct_fpr": float((-dm > t).mean()),
            "exact_matches": int((dm < 1e-9).sum()), "exact_matches_nonmembers": int((dn < 1e-9).sum())}, lab, s


def fidelity(X, S):
    cont = [c for c in X if X[c].nunique() > 10]
    smd = {c: abs(X[c].mean() - S[c].mean()) / (X[c].std() or 1) for c in X}
    d = (X.corr() - S.corr()).abs().to_numpy()
    return {"max_standardized_mean_difference": float(max(smd.values())),
            "mean_abs_correlation_difference": float(np.nanmean(d[np.triu_indices(len(d), 1)])),
            "continuous_features": len(cont)}
