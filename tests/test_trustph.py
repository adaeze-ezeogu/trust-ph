import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).parents[1]))
from trustph import ingest, model as M, privacy, security as sec


def toy(n=1500, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame(r.normal(size=(n, 6)), columns=list("abcdef"))
    return X, pd.Series((r.random(n) < 1 / (1 + np.exp(-X.a - .5 * X.b))).astype(int))


def test_roles():
    with pytest.raises(PermissionError):
        sec.require("analyst", "ingest")
    sec.require("steward", "ingest")


def test_audit_log_detects_tampering(tmp_path):
    a = sec.AuditLog(tmp_path / "l.jsonl")
    a.write("analyst", "x", n=1); a.write("analyst", "y", n=2)
    assert a.verify()
    t = a.path.read_text().replace('"n": 1}', '"n": 9}', 1)
    assert t != a.path.read_text()
    a.path.write_text(t)
    assert not a.verify()


def test_manifest_detects_change(tmp_path):
    f = tmp_path / "a.txt"; f.write_text("one")
    sec.write_manifest([f], tmp_path / "m.json")
    f.write_text("two")
    assert sec.verify_manifest(tmp_path, tmp_path / "m.json") == {"a.txt": False}


def test_pseudonym_depends_on_key():
    assert sec.pseudonym(b"a", "1") != sec.pseudonym(b"b", "1")


def test_attack_flags_leaky_but_not_random():
    X, y = toy(); Z, _ = toy(seed=1); S, _ = toy(seed=2)
    assert privacy.membership(X, Z, privacy.leaky(X, y, 0)[0])[0]["auc"] > .9
    assert abs(privacy.membership(X, Z, S)[0]["auc"] - .5) < .05


def test_copula_preserves_prevalence_and_means():
    X, y = toy(); S, ys = privacy.copula(X, y, 0)
    assert abs(ys.mean() - y.mean()) < .01
    assert (S.mean() - X.mean()).abs().max() < .12


def test_top_selects_exact_fraction():
    assert M.top(np.arange(200), .1).sum() == 20


def test_audit_attributes_are_not_predictors():
    assert "race" not in ingest.PREDICTORS and "county_size" not in ingest.PREDICTORS
    assert not set(ingest.TARGETS) & set(ingest.PREDICTORS)


def test_published_results_reproduce(tmp_path):
    """Rerun the published table and compare with the committed results."""
    import shutil, subprocess
    root = Path(__file__).parents[1]
    for d in ("trustph", "data"):
        shutil.copytree(root / d, tmp_path / d)
    for f in ("run.py", "config.json"):
        shutil.copy(root / f, tmp_path / f)
    for args in (["ingest", "--table", "data/table_v0.1.csv.gz"], ["evaluate"], ["verify"]):
        subprocess.run([sys.executable, "run.py", *args], cwd=tmp_path, check=True, capture_output=True)
    new = json.loads((tmp_path / "results/results.json").read_text())
    old = json.loads((root / "results/results.json").read_text())
    for g, h in zip(new["gates"], old["gates"]):
        assert g["passed"] == h["passed"] and abs(g["value"] - h["value"]) < 0.005
