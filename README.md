# TRUST-PH v0.1 (preliminary prototype)

An open workflow for population health risk stratification that measures predictive
usefulness, explanation stability, subgroup performance, disclosure risk and workflow
security together, and reports every check whether it passes or fails.

The name TRUST-PH reflects five design objectives for population health (PH) methods: transparency, representativeness, unbiasedness, security, and testing.

**Status:** early prototype on synthetic patients. Not validated on real patients, not
peer reviewed, not a clinical device, and not for use in care decisions.

## Results of v0.1

11,907 synthetic adults (Synthea, Georgia). Outcome: a new major chronic condition within
three years (10.6%). Thresholds were set in `config.json` before the full run.

| Check | Value | Required | Result |
|---|---|---|---|
| Discrimination (AUROC) | 0.686 | >= 0.7 | **Fail** |
| Calibration slope | 0.966 | 0.8 to 1.25 | Pass |
| Observed/expected ratio | 0.995 | 0.8 to 1.25 | Pass |
| Largest subgroup AUROC gap | 0.075 | <= 0.05 | **Fail** |
| Subgroups outside O/E range | 1 | 0 | **Fail** |
| Explanation stability (top-5 Jaccard) | 0.524 | >= 0.6 | **Fail** |
| Synthetic-data AUROC loss | 0.018 | <= 0.05 | Pass |
| Membership-inference AUC | 0.504 | <= 0.55 | Pass |

Selecting the top 10% of patients by predicted **need** found 23.3% of future need;
selecting by predicted **cost** found 5.1%. This applies to synthetic data only.

The eight checks do not cover one gap: the top 10% list found 16.7% of need among women and
29.3% among men, and 17.7% among Black and 26.4% among White patients (the race difference is
statistically uncertain). A ninth check is planned for v0.2. Failures are discussed in `docs/TRUST-PH_Protocol_v0.1.docx`.

## Reproduce

Developed with Python 3.13.

    pip install -r requirements.txt
    python run.py ingest --table data/table_v0.1.csv.gz
    python run.py evaluate
    python run.py verify
    python -m pytest

To rebuild the table from raw data, generate patients with Synthea (build `42693e9`):

    java -jar synthea-with-dependencies.jar -s 20261223 -cs 20261223 -r 20251231 -e 20251231 \
      -p 12000 -a 18-90 Georgia --exporter.csv.export true \
      --exporter.fhir.export false --exporter.hospital.fhir.export false \
      --exporter.practitioner.fhir.export false --exporter.years_of_history 0

then run `python run.py ingest --csv <folder> --counties demographics.csv`, where
`demographics.csv` is `geography/demographics.csv` from inside the Synthea jar.
Raw output is about 9 GB. Regenerating the patients has not been tested for exact equality.

## Layout

| Path | Purpose |
|---|---|
| `trustph/ingest.py` | cohort, need outcome, predictors, removal of identifiers |
| `trustph/model.py` | need model, recalibration, subgroup audit |
| `trustph/explain.py` | SHAP drivers, stability, clinical direction |
| `trustph/privacy.py` | synthetic copy, usefulness, membership inference |
| `trustph/security.py` | roles, pseudonyms, audit log, integrity checks |
| `config.json` | settings and release thresholds |
| `results/` | full results, subgroup table, integrity manifest |

## License

MIT. Patient data are synthetic and were generated with Synthea.
