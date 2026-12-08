Status: placeholder. Nothing here has been run yet.

# Transaction anomaly detection

Unsupervised and supervised scoring of transactions, ranked to fill a fixed daily review capacity, with SHAP-based reasons rendered as plain sentences.

The public description of this build is at https://www.coreferent.com/work/anomaly-detection-for-transactions. This repository will hold the code, the scripts that produce every figure, and the results files. No figure will be published before a finished run of these scripts produces it.

## Design

- Features a reviewer understands: amount relative to the account's history, time of day, velocity, account and instrument age, mismatches between linked records.
- Unsupervised: isolation forest plus PyOD comparisons (ECOD, COPOD).
- Supervised: XGBoost on reviewer decisions; delayed labels handled by a label-maturity window.
- Combined score by rank averaging; daily queue = top k where k is the review capacity.
- Reasons: top SHAP contributions mapped to sentence templates per feature.

## Planned stages

- [ ] Load the public card dataset and make a time-ordered split
- [ ] Unsupervised models
- [ ] Supervised model
- [ ] Score combination and capacity queue
- [ ] Reason templates from SHAP
- [ ] Evaluation report

## Datasets

| Name | Licence | Link |
|---|---|---|
| Credit card transactions (OpenML 1597) | Public, as listed on OpenML | https://www.openml.org/d/1597 |

## Models

None.

## Libraries

| Name | Licence | Link |
|---|---|---|
| scikit-learn | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |
| PyOD | BSD-2-Clause | https://github.com/yzhao062/pyod |
| XGBoost | Apache-2.0 | https://github.com/dmlc/xgboost |
| SHAP | MIT | https://github.com/shap/shap |

Licences were read on each repository, model card or dataset page on 8 December 2026. Check them again before any release, because they can change.

## Measurement plan

- Metric 1: precision at k and recall at k, where k is a fixed daily review capacity, on a time-ordered test period.
- Metric 2: average precision (area under the precision-recall curve).
- Baselines: a single amount rule (flag the largest k), and isolation forest alone.
- Every run writes its settings, versions and scores to `results/`, and the figures on the public page are copied from those files only.

## Layout

- `src/anomaly_detection_for_transactions/`: the package.
- `scripts/`: one script per stage, runnable from the command line.
- `tests/`: unit tests for checks, graders and metrics.
- `results/`: results files from finished runs.

## Licence

MIT. See `LICENSE`. Datasets and models keep their own licences, listed above.
