"""Components 1 and 4: need-based risk models, calibration and subgroup audit."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logistic(seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))


def boosted(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=8,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=seed)


CANDIDATES = {"logistic_regression": logistic, "gradient_boosting": boosted}


def cost_model(seed):
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=150, max_leaf_nodes=8,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=seed)


def select(X, y, seed):
    """Pick the candidate with the lower cross-validated Brier score (training data only)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = {}
    for n, f in CANDIDATES.items():
        p = cross_val_predict(f(seed), X, y, cv=cv, method="predict_proba")[:, 1]
        out[n] = {"cv_auroc": roc_auc_score(y, p), "cv_brier": brier_score_loss(y, p)}
    return min(out, key=lambda n: out[n]["cv_brier"]), out


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """Recalibration fitted on the calibration split, never on test data."""
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
        return self

    def __call__(self, p):
        return self.m.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def slope(y, p):
    return float(LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y).coef_[0, 0])


def top(score, frac):
    k = int(round(len(score) * frac))
    s = np.zeros(len(score), bool)
    s[np.argsort(-np.asarray(score), kind="stable")[:k]] = True
    return s


def metrics(y, p):
    y = np.asarray(y)
    return {"n": int(len(y)), "events": int(y.sum()), "prevalence": float(y.mean()),
            "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "calibration_slope": slope(y, p),
            "observed_expected": float(y.mean() / np.mean(p))}


def boot(fn, n, seed, *arrays):
    """Percentile 95% interval, resampling patients."""
    r = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    out = []
    for _ in range(n):
        i = r.integers(0, len(arrays[0]), len(arrays[0]))
        try:
            out.append(fn(*[a[i] for a in arrays]))
        except ValueError:
            pass
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def subgroups(df, y, p, cfg):
    sel = top(p, cfg["selection_fraction"])
    rows = []
    for col in ["sex", "race", "age_band", "county_size"]:
        for g in sorted(df[col].unique()):
            m = (df[col] == g).to_numpy()
            yy, pp = np.asarray(y)[m], np.asarray(p)[m]
            row = {"attribute": col, "group": g, "n": int(m.sum()), "events": int(yy.sum()),
                   "need_rate": float(yy.mean()), "mean_predicted": float(pp.mean()),
                   "observed_expected": float(yy.mean() / pp.mean()),
                   "selection_rate": float(sel[m].mean()),
                   "sensitivity_at_selection": float(sel[m][yy == 1].mean()) if yy.sum() else None,
                   "evaluable": bool(m.sum() >= cfg["min_subgroup_n"] and yy.sum() >= cfg["min_subgroup_events"])}
            if row["evaluable"]:
                row["auroc"] = roc_auc_score(yy, pp)
                row["auroc_ci"] = boot(roc_auc_score, 500, cfg["seed"], yy, pp)
                row["oe_ci"] = boot(lambda a, b: a.mean() / b.mean(), 500, cfg["seed"], yy, pp)
            rows.append(row)
    return pd.DataFrame(rows)
