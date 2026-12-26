"""TRUST-PH v0.1 prototype: one command, one evaluation report.

    python run.py ingest --table data/table_v0.1.csv.gz      (published table)
    python run.py ingest --csv <synthea csv folder> --counties demographics.csv
    python run.py evaluate
    python run.py verify
"""
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from trustph import explain, ingest, model as M, privacy, security as sec

ROOT = Path(__file__).parent
WORK, RES = ROOT / "work", ROOT / "results"
CFG = json.loads((ROOT / "config.json").read_text())
log = sec.AuditLog(WORK / "audit_log.jsonl")


def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (float, np.floating)): return None if np.isnan(o) else round(float(o), 4)
    return o


def do_ingest(a):
    sec.require("steward", "ingest")
    if a.table:  # published derived table, already pseudonymised
        df = pd.read_csv(a.table, index_col="pid")
    elif a.csv and a.counties:
        df = ingest.build(a.csv, a.counties, CFG, sec.load_key(WORK / "pseudonym.key"))
    else:
        raise SystemExit("give --table, or both --csv and --counties")
    df.to_csv(WORK / "table.csv")
    sec.write_manifest([WORK / "table.csv", ROOT / "config.json"], WORK / "input_manifest.json")
    log.write("steward", "ingest", rows=len(df), table_sha256=sec.sha256(WORK / "table.csv"))
    print(f"{len(df)} adults, need rate {df.need.mean():.3f}")


def do_evaluate(a):
    sec.require("analyst", "model")
    man = json.loads((WORK / "input_manifest.json").read_text())
    if man["table.csv"] != sec.sha256(WORK / "table.csv") or man["config.json"] != sec.sha256(ROOT / "config.json"):
        raise SystemExit("integrity check failed: table or config changed since ingest")
    seed, G = CFG["seed"], CFG["gates"]
    # Pseudonyms differ per installation, so order rows by content for reproducibility.
    df = pd.read_csv(WORK / "table.csv", index_col="pid")
    df = df.sort_values(list(df.columns), kind="stable").reset_index(drop=True)
    X, y = df[ingest.PREDICTORS].astype(float), df.need
    tr, rest = train_test_split(df.index, train_size=CFG["split"]["train"], stratify=y, random_state=seed)
    ca, te = train_test_split(rest, train_size=.5, stratify=y[rest], random_state=seed)
    log.write("analyst", "split", train=len(tr), calibration=len(ca), test=len(te))
    R = {"version": CFG["version"], "software": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "shap": shap.__version__}}
    R["cohort"] = {"n": len(df), "need_events": int(y.sum()), "need_rate": y.mean(), "median_age": df.age.median(),
                   "train": len(tr), "calibration": len(ca), "test": len(te),
                   "new_onset": {c[4:]: int(df[c].sum()) for c in df if c.startswith("new_")},
                   "missing": X.isna().mean()[lambda s: s > 0].to_dict()}

    # 1. need-based model
    best, cv = M.select(X.loc[tr], y[tr], seed)
    fac = M.CANDIDATES[best]
    clf = fac(seed).fit(X.loc[tr], y[tr])
    cal = M.Platt().fit(clf.predict_proba(X.loc[ca])[:, 1], y[ca])
    p = cal(clf.predict_proba(X.loc[te])[:, 1])
    yt = y[te].to_numpy()
    perf = M.metrics(yt, p)
    perf["auroc_ci"] = M.boot(roc_auc_score, CFG["bootstrap_ci"], seed, yt, p)
    perf["oe_ci"] = M.boot(lambda a, b: a.mean() / b.mean(), CFG["bootstrap_ci"], seed, yt, p)
    perf["slope_ci"] = M.boot(M.slope, 300, seed, yt, p)
    age = M.logistic(seed).fit(X.loc[tr, ["age"]], y[tr])
    perf["age_only_auroc"] = roc_auc_score(yt, age.predict_proba(X.loc[te, ["age"]])[:, 1])
    R["selection"], R["selected_model"], R["performance"] = cv, best, perf
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    R["calibration_deciles"] = [{"predicted": p[q == i].mean(), "observed": yt[q == i].mean()} for i in range(10)]

    # need versus cost as the prediction target
    cm = M.cost_model(seed).fit(X.loc[tr], np.log1p(df.cost_future[tr]))
    pc = cm.predict(X.loc[te])
    ct = df.cost_future[te].to_numpy()
    f = CFG["selection_fraction"]
    cap = lambda yy, s: yy[M.top(s, f)].sum() / yy.sum()
    R["target_comparison"] = {
        "selection_fraction": f,
        "need_captured_by_need_model": cap(yt, p), "need_captured_by_cost_model": cap(yt, pc),
        "difference_ci": M.boot(lambda a, b, c: cap(a, b) - cap(a, c), CFG["bootstrap_ci"], seed, yt, p, pc),
        "need_rate_in_need_selected": yt[M.top(p, f)].mean(), "need_rate_in_cost_selected": yt[M.top(pc, f)].mean(),
        "cost_model_auroc_for_top_decile_cost": roc_auc_score(M.top(ct, f), pc),
        "cost_model_auroc_for_need": roc_auc_score(yt, pc),
        "overlap_of_selected": float((M.top(p, f) & M.top(pc, f)).sum() / M.top(p, f).sum())}

    # 4. subgroup audit
    sg = M.subgroups(df.loc[te], yt, p, CFG)
    sg.to_csv(RES / "subgroup_audit.csv", index=False, float_format="%.4f")
    R["subgroups"] = sg.to_dict("records")
    ev = sg[sg.evaluable]
    # A gap needs at least two groups large enough to compare.
    gaps = ev.groupby("attribute").auroc.agg(lambda s: s.max() - s.min() if len(s) > 1 else np.nan).dropna().to_dict()
    gap = max(gaps.values()) if gaps else None
    R["subgroup_auroc_gaps"] = gaps

    # Reported, not gated in v0.1: does the top-10% list find need equally well in each group?
    sel = M.top(p, CFG["selection_fraction"])
    R["need_found_gaps"] = {}
    for col, a, b in (("sex", "M", "F"), ("race", "white", "black")):
        g = df.loc[te, col].to_numpy()
        found = lambda yy, ss, gg, k: ss[(gg == k) & (yy == 1)].mean()
        gapf = lambda yy, ss, gg: found(yy, ss, gg, a) - found(yy, ss, gg, b)
        R["need_found_gaps"][col] = {"groups": [a, b], "found": [found(yt, sel, g, a), found(yt, sel, g, b)],
                                     "difference": gapf(yt, sel, g),
                                     "difference_ci": M.boot(gapf, CFG["bootstrap_ci"], seed, yt, sel, g)}

    # 3. explanations
    sv = explain.shap_values(clf, X.loc[te], X.loc[tr])
    imp = pd.Series(np.abs(sv).mean(0), X.columns).sort_values(ascending=False)
    st = explain.stability(fac, X.loc[tr], y[tr], X.loc[te], CFG["stability_refits"], CFG["top_k_drivers"], seed)
    di = explain.directions(sv, X.loc[te])
    R["explanations"] = {"mean_abs_shap": imp.to_dict(), **st, "directions": di}

    # 2. synthetic data: usefulness and disclosure risk, scored together
    R["privacy"] = {}
    real_auc = roc_auc_score(yt, clf.predict_proba(X.loc[te])[:, 1])
    non = X.loc[ca]
    for name, (Xs, ys) in {"copula": privacy.copula(X.loc[tr], y[tr], seed),
                           "leaky_positive_control": privacy.leaky(X.loc[tr], y[tr], seed)}.items():
        s = roc_auc_score(yt, fac(seed).fit(Xs, ys).predict_proba(X.loc[te])[:, 1])
        mia, lab, sc = privacy.membership(X.loc[tr], non, Xs)
        mia["auc_ci"] = M.boot(roc_auc_score, 300, seed, lab, sc)
        R["privacy"][name] = {"auroc_trained_on_reference": real_auc, "auroc_trained_on_synthetic": s,
                              "auroc_loss": real_auc - s, "membership_inference": mia, "fidelity": privacy.fidelity(X.loc[tr], Xs)}

    # release gates (thresholds fixed in config.json)
    inside = lambda v, r: r[0] <= v <= r[1]
    cp = R["privacy"]["copula"]
    bad = ev[~ev.observed_expected.apply(lambda v: inside(v, G["subgroup_observed_expected"]))]
    ne = sg[~sg.evaluable]
    gate = [("Discrimination (AUROC)", perf["auroc"], f">= {G['auroc_min']}", perf["auroc"] >= G["auroc_min"]),
            ("Calibration slope", perf["calibration_slope"], f"{G['calibration_slope']}", inside(perf["calibration_slope"], G["calibration_slope"])),
            ("Observed/expected ratio", perf["observed_expected"], f"{G['observed_expected']}", inside(perf["observed_expected"], G["observed_expected"])),
            ("Largest subgroup AUROC gap", gap, f"<= {G['subgroup_auroc_gap_max']}", None if gap is None else gap <= G["subgroup_auroc_gap_max"]),
            ("Subgroups outside O/E range", len(bad), "0", len(bad) == 0),
            ("Explanation stability (top-5 Jaccard)", st["topk_jaccard"], f">= {G['topk_jaccard_min']}", st["topk_jaccard"] >= G["topk_jaccard_min"]),
            ("Synthetic-data AUROC loss", cp["auroc_loss"], f"<= {G['tstr_auroc_loss_max']}", cp["auroc_loss"] <= G["tstr_auroc_loss_max"]),
            ("Membership-inference AUC", cp["membership_inference"]["auc"], f"<= {G['membership_auc_max']}", cp["membership_inference"]["auc"] <= G["membership_auc_max"])]
    R["gates"] = [dict(zip(("check", "value", "threshold", "passed"), g)) for g in gate]
    R["gate_notes"] = {"subgroups_outside_oe": [f"{r.attribute}: {r.group}" for r in bad.itertuples()],
                       "subgroups_not_evaluable": [f"{r.attribute}: {r.group}" for r in ne.itertuples()]}
    (RES / "results.json").write_text(json.dumps(clean(R), indent=2) + "\n")
    log.write("analyst", "evaluate", results_sha256=sec.sha256(RES / "results.json"))
    sec.write_manifest([RES / "results.json", RES / "subgroup_audit.csv"], RES / "manifest.json")
    for g in R["gates"]:
        mark = "NOT EVALUABLE" if g["passed"] is None else "PASS" if g["passed"] else "FAIL"
        print(mark, g["check"], None if g["value"] is None else round(float(g["value"]), 3), "required", g["threshold"])


def do_verify(a):
    sec.require("reviewer", "verify")
    files = sec.verify_manifest(RES, RES / "manifest.json")
    ok = all(files.values()) and log.verify()
    print("results unchanged:", files, "| audit log intact:", log.verify())
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    i = s.add_parser("ingest"); i.add_argument("--csv"); i.add_argument("--counties"); i.add_argument("--table")
    s.add_parser("evaluate"); s.add_parser("verify")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    {"ingest": do_ingest, "evaluate": do_evaluate, "verify": do_verify}[a.cmd](a)
