"""Component 3: explanations that are tested rather than assumed."""
import itertools
import numpy as np
import shap
from scipy.stats import spearmanr

# Direction expected from clinical knowledge, written before results were seen.
EXPECTED = {"age": 1, "bmi": 1, "sbp": 1, "hba1c": 1, "glucose": 1, "ldl": 1, "triglycerides": 1,
            "hdl": -1, "egfr": -1, "ever_smoked": 1, "prediabetes": 1, "obesity": 1}


def shap_values(model, X, background):
    if hasattr(model, "named_steps"):
        pre, clf = model[:-1], model[-1]
        bg = pre.transform(background)
        return shap.LinearExplainer(clf, shap.maskers.Independent(bg, max_samples=len(bg))).shap_values(pre.transform(X))
    return shap.TreeExplainer(model).shap_values(X)


def stability(factory, X, y, Xref, refits, k, seed):
    r = np.random.default_rng(seed)
    imps = []
    for i in range(refits):
        j = r.integers(0, len(X), len(X))
        m = factory(seed + i).fit(X.iloc[j], y.iloc[j])
        imps.append(np.abs(shap_values(m, Xref, X.iloc[j])).mean(0))
    tops = [set(np.argsort(-v)[:k]) for v in imps]
    pairs = list(itertools.combinations(range(refits), 2))
    cols = np.array(X.columns)
    freq = {cols[f]: float(np.mean([f in t for t in tops])) for f in set().union(*tops)}
    return {"topk_jaccard": float(np.mean([len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in pairs])),
            "rank_spearman": float(np.mean([spearmanr(imps[a], imps[b])[0] for a, b in pairs])),
            "topk_frequency": dict(sorted(freq.items(), key=lambda t: -t[1]))}


def directions(sv, X):
    out = {}
    for f, want in EXPECTED.items():
        i = list(X.columns).index(f)
        ok = X[f].notna().to_numpy()
        if np.std(sv[ok, i]) < 1e-9 or X.loc[ok, f].nunique() < 2:
            out[f] = {"expected": want, "observed": 0.0, "agrees": None}
            continue
        rho = float(spearmanr(X.loc[ok, f], sv[ok, i])[0])
        out[f] = {"expected": want, "observed": rho, "agrees": bool(np.sign(rho) == want)}
    return out
