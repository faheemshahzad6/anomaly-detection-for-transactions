# Transaction anomaly detection with a fixed review capacity

Built and measured by [Coreferent](https://www.coreferent.com): how many card frauds a supervised model and an unsupervised one catch with a fixed number of reviews. Write-up: [coreferent.com/work/anomaly-detection-for-transactions](https://www.coreferent.com/work/anomaly-detection-for-transactions). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository ranks card transactions for a review team that can check only a fixed number each
shift, and gives each flagged transaction its reasons as short sentences. It compares two kinds
of scorer on the same time-ordered test period: unsupervised models that need no labels (an
isolation forest and ECOD), and a supervised LightGBM model trained on past fraud labels, plus
two ways of combining them. The main measure is how many frauds land inside the review queue
when each 4-hour shift gets 50 places, with average precision over the whole period beside it.
<!-- headline:start -->
On the held-out test period (92,576 transactions over the last 12 hours of the two days, 115 of them fraud), a review queue of 50 per 4-hour shift (150 in all) filled by the isolation forest alone catches 1 of them (0.9%). Filled by the supervised LightGBM model it catches 87 (75.7%), and by the rank average of the two 60 (52.2%). Largest amounts first catches 0, and a random pick would catch about 0.2.
<!-- headline:end -->
The unsupervised scorers only worked in the quiet night hours of the validation period, and the
equal-weight combination lost frauds against the supervised model alone, so on this data the
supervised model is the one to use. Everything ran on one laptop CPU in under a minute, and every
number in the tables below is read from the files in `results/`.

## Results

<!-- results:start -->
| Scorer | Frauds caught by a queue of 50 per 4-hour shift (recall, 95% interval) | Share of the queue that is fraud (precision) | Average precision over the whole period |
|---|---|---|---|
| Random pick (expected) | 0.2% | 0.1% | 0.1% |
| Amount rule (largest amounts first) | **0 of 115** (0.0%, 0.0% to 3.2%) | 0.0% | 0.002 |
| Isolation forest (no labels) | **1 of 115** (0.9%, 0.2% to 4.8%) | 0.7% | 0.037 |
| Isolation forest on the 28 components only (no labels) | **2 of 115** (1.7%, 0.5% to 6.1%) | 1.3% | 0.035 |
| ECOD (no labels) | **2 of 115** (1.7%, 0.5% to 6.1%) | 1.3% | 0.058 |
| LightGBM (trained on labels) | **87 of 115** (75.7%, 67.1% to 82.6%) | 58.0% | 0.781 |
| Rank average of isolation forest and LightGBM | **60 of 115** (52.2%, 43.1% to 61.1%) | 40.0% | 0.410 |
| Rank average of isolation forest, ECOD and LightGBM | **55 of 115** (47.8%, 38.9% to 56.9%) | 36.7% | 0.334 |
| LightGBM queue with 10% of places kept for the isolation forest's top picks | **85 of 115** (73.9%, 65.2% to 81.1%) | 56.7% | not a single score |

The same queues at other capacities, on the test period. Each cell is the number of frauds caught, with the share of the queue that is fraud in brackets.

| Review capacity | Amount rule (largest amounts first) | Isolation forest (no labels) | LightGBM (trained on labels) | Rank average of isolation forest and LightGBM | LightGBM queue with 10% of places kept for the isolation forest's top picks |
|---|---|---|---|---|---|
| 10 per 4-hour shift (30 in all) | 0 (0.0%) | 0 (0.0%) | 30 (100.0%) | 18 (60.0%) | 27 (90.0%) |
| 25 per 4-hour shift (75 in all) | 0 (0.0%) | 0 (0.0%) | 63 (84.0%) | 42 (56.0%) | 58 (77.3%) |
| 50 per 4-hour shift (150 in all) | 0 (0.0%) | 1 (0.7%) | 87 (58.0%) | 60 (40.0%) | 85 (56.7%) |
| 100 per 4-hour shift (300 in all) | 0 (0.0%) | 7 (2.3%) | 92 (30.7%) | 85 (28.3%) | 91 (30.3%) |

Which frauds each scorer puts in the 50-per-shift queue on the test period. The unsupervised models never saw a label, so frauds that only they catch are the ones a label-trained model would miss.

| Pair (first and second) | Caught by both | Only by the first | Only by the second | By neither |
|---|---|---|---|---|
| Isolation forest (no labels) and LightGBM (trained on labels) | 1 | 0 | 86 | 28 |
| ECOD (no labels) and LightGBM (trained on labels) | 2 | 0 | 85 | 28 |

The validation period, measured the same way. LightGBM's stopping point was chosen on this period, so its numbers here are slightly flattering; the test period above was not used for any choice.

| Scorer | Frauds caught by a queue of 50 per 4-hour shift (recall, 95% interval) | Share of the queue that is fraud (precision) | Average precision over the whole period |
|---|---|---|---|
| Random pick (expected) | 0.4% | 0.2% | 0.2% |
| Amount rule (largest amounts first) | **1 of 84** (1.2%, 0.2% to 6.4%) | 0.7% | 0.002 |
| Isolation forest (no labels) | **52 of 84** (61.9%, 51.2% to 71.6%) | 34.7% | 0.392 |
| Isolation forest on the 28 components only (no labels) | **51 of 84** (60.7%, 50.0% to 70.5%) | 34.0% | 0.404 |
| ECOD (no labels) | **55 of 84** (65.5%, 54.8% to 74.8%) | 36.7% | 0.424 |
| LightGBM (trained on labels) | **76 of 84** (90.5%, 82.3% to 95.1%) | 50.7% | 0.830 |
| Rank average of isolation forest and LightGBM | **65 of 84** (77.4%, 67.4% to 85.0%) | 43.3% | 0.782 |
| Rank average of isolation forest, ECOD and LightGBM | **64 of 84** (76.2%, 66.1% to 84.0%) | 42.7% | 0.761 |
| LightGBM queue with 10% of places kept for the isolation forest's top picks | **76 of 84** (90.5%, 82.3% to 95.1%) | 50.7% | not a single score |

Shift by shift, validation and test periods together, with the queue of each shift scored on its own. The first validation shift starts at hour 26, so it covers only two hours.

| Shift | Transactions | Frauds | Caught by isolation forest (top 50) | Caught by LightGBM (top 50) | Caught by rank average (top 50) |
|---|---|---|---|---|---|
| hour 26 to 28 | 3,423 | 40 | 38 | 38 | 38 |
| hour 28 to 32 | 8,581 | 23 | 13 | 20 | 20 |
| hour 32 to 36 | 29,706 | 21 | 1 | 18 | 7 |
| hour 36 to 40 | 32,634 | 38 | 0 | 29 | 17 |
| hour 40 to 44 | 33,038 | 55 | 0 | 42 | 33 |
| hour 44 to 48 | 26,904 | 22 | 1 | 16 | 10 |

The periods. The split is by time: every model is fitted on the first 26 hours and judged on later hours.

| Period | Hours since the first transaction | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| Training | hour 0 to 26 | 150,521 | 293 | 0.19% |
| Validation | hour 26 to 36 | 41,710 | 84 | 0.20% |
| Test | hour 36 to 48 | 92,576 | 115 | 0.12% |

| Training run | Measured |
|---|---|
| LightGBM rounds kept (early stopping on validation average precision) | 256 of 356 run |
| Validation average precision at the kept round | 0.830 |
| LightGBM training time | 3.4 seconds on 4 CPU threads |
| Isolation forest fit and score | 1.1 seconds |
| ECOD fit and score | 4.6 seconds |
<!-- results:end -->

### Example reasons

These are the three highest-ranked confirmed frauds and the two highest-ranked false alarms in
the test queue of the rank-average scorer. The reasons come from LightGBM's own per-feature
contributions (TreeSHAP), so they explain the supervised part of the score. Each sentence names
a feature that pushed the score up and says where its value sits among normal training
transactions.

<!-- examples:start -->
- Position 1 of 50 in its shift (hour 42.2); actually **fraud**.
  - Hidden component V14 is -8.76, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.20 and 1.40).
  - Hidden component V10 is -3.99, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.33 and 1.45).
  - Hidden component V4 is 3.60, higher than 99.3% of normal transactions (the middle 90% of normal ones lie between -2.05 and 2.41).
- Position 2 of 50 in its shift (hour 44.07); actually **fraud**.
  - Hidden component V14 is -4.57, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.20 and 1.40).
  - Hidden component V10 is -3.27, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.33 and 1.45).
  - Hidden component V4 is 5.10, higher than 99.9% of normal transactions (the middle 90% of normal ones lie between -2.05 and 2.41).
- Position 1 of 50 in its shift (hour 38.97); actually **fraud**.
  - Hidden component V14 is -4.35, lower than 99.8% of normal transactions (the middle 90% of normal ones lie between -1.20 and 1.40).
  - Hidden component V10 is -5.11, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.33 and 1.45).
  - Hidden component V4 is 2.50, higher than 96% of normal transactions (the middle 90% of normal ones lie between -2.05 and 2.41).
- Position 1 of 50 in its shift (hour 46.17); actually **not fraud**.
  - Hidden component V14 is -6.80, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.20 and 1.40).
  - Hidden component V10 is -12.01, lower than 99.9% of normal transactions (the middle 90% of normal ones lie between -1.33 and 1.45).
  - Hidden component V4 is 15.30, higher than 99.9% of normal transactions (the middle 90% of normal ones lie between -2.05 and 2.41).
- Position 2 of 50 in its shift (hour 42.35); actually **not fraud**.
  - Hidden component V14 is -2.89, lower than 99% of normal transactions (the middle 90% of normal ones lie between -1.20 and 1.40).
  - Hidden component V4 is 8.23, higher than 99.9% of normal transactions (the middle 90% of normal ones lie between -2.05 and 2.41).
  - Hidden component V12 is -1.67, lower than 93% of normal transactions (the middle 90% of normal ones lie between -2.04 and 1.29).

Across all 150 transactions in the test queue, the features that appear most often among the top three reasons are V14 143 times, V4 125 times, V10 85 times, V12 44 times, V20 36 times.
<!-- examples:end -->

The dataset publishes its features only as anonymised components (V1 to V28 come from a
principal component analysis of hidden original fields), so a sentence can say that component
V14 is far outside its normal range but cannot say what V14 means, and the same few components
explain almost every flag. With real fields such as the amount compared with the account's
history, the time since the card was added or the number of recent attempts, the same templates
would read as reasons a reviewer can check against the record. Here they show the mechanism, not
a finished reviewer experience.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and about 150 MB of disk for the data. On an Apple M3 Max
laptop the four compute stages together take under one minute.

```bash
uv sync
mkdir -p data/raw
curl -L -o data/raw/creditcard.arff https://openml.org/data/v1/download/1673544/creditcard.arff
uv run python scripts/prepare_data.py   # time split and hour feature
uv run python scripts/baseline.py       # amount rule, isolation forests and ECOD
uv run python scripts/train.py          # LightGBM with early stopping on validation
uv run python scripts/evaluate.py       # queues, metrics and example reasons
uv run python scripts/make_tables.py    # writes the tables above from results/*.json
uv run pytest
```

`ADT_THREADS` sets the number of CPU threads (default 4). `ADT_SMOKE=1` runs every stage on a
small slice (all frauds plus 5% of normal transactions) and writes to `results/runs/smoke/`,
which git ignores. `scripts/make_tables.py --check` fails when the README no longer matches the
results files. The trained LightGBM model is written to `models/lgbm.txt`, which git ignores;
`scripts/train.py` regenerates it in seconds.

## How it works

**The split is by time, and the queue is per shift.** The dataset covers two days, so the first
26 hours train every model, hours 26 to 36 are the validation period, and hours 36 to 48 are the
test period that no choice looked at. The two boundaries were set by looking at how many frauds
fall in each hour, so that validation and test both hold enough frauds to measure, before any
model was trained. A random split would let the models see later frauds from the same attack
bursts during training. The site description of this build talks about a daily review capacity;
with only two days of data there is no second day to test on, so the day is replaced by 4-hour
shifts. Each shift gets a queue of the 50 highest-scored transactions, three shifts and 150
reviews across the test period, and the cut-off moves with each shift's volume because it is a
count, not a score threshold. The capacity table shows 10, 25, 50 and 100 places per shift.

**The scorers.** The isolation forest (300 trees, 256 transactions per tree) and ECOD are fitted
on the training period without its labels; they score how unusual a transaction is. LightGBM is
trained on the training labels and stops adding trees when average precision on the validation
period stops improving. The amount rule, which flags the largest amounts first, is the simplest
baseline a team might start with. Each score is turned into its percentile among the validation
period's scores (no labels used), so the scorers share one scale, and the combined scorer is the
plain average of those percentiles. The second combination keeps the LightGBM queue but reserves
10% of each shift's places for the isolation forest's top picks, the usual way to leave room for
new kinds of fraud that no label describes yet.

**Why the unsupervised scores fail on the test period.** The shift-by-shift table shows it. The
first validation shift is a quiet night stretch with a burst of frauds, and there the isolation
forest fills its queue with almost all of them. The daytime shifts are many times busier, so a
queue of 50 is a much thinner slice of the volume, and the transactions most different from the
rest are mostly legitimate; the amount rule's empty queue shows that a large amount alone
means nothing here. After seeing the weak test result we added one
variation, the same forest on the 28 components only (no amount, no hour), to check whether
those two features caused it. It did not change the result, so the original design stays, and
both rows are shown. No other variation was tried.

**Why equal-weight rank averaging hurts here.** Averaging percentiles gives the weak unsupervised
score the same weight as the strong supervised one, so it pushes frauds that LightGBM ranks well
out of the queue. The validation period already showed this (the combination caught fewer
frauds than LightGBM alone there too), so a team choosing on validation would pick LightGBM
alone or a small reserve of places, not the equal average.

**Reasons.** LightGBM returns each prediction's split into per-feature contributions in log-odds
(`pred_contrib`, the TreeSHAP method), so no separate SHAP library is needed. The three features
with the largest positive contributions become sentences from one template per feature kind:
the amount and the hour get their own wording, and each component is placed against the normal
training transactions with its middle 90% range.

## What this does not show

- Two days of one European card issuer's transactions from September 2013, with about a hundred
  frauds in the test period. The 95% interval on each recall figure is wide, and a different
  period or issuer could rank the scorers differently, especially the unsupervised ones, which
  did well in one night shift and badly in the daytime.
- The features are anonymised components, so the build cannot use the reviewer-friendly features
  the design calls for (amount against the account's history, velocity, account and card age,
  links to other records). There is no account or card identifier in the data, so nothing
  per-account is possible.
- One seed and one setting per model. The isolation forest, ECOD and LightGBM settings were set
  before the run; only LightGBM's number of trees was chosen, on validation.
- The labels are final fraud labels, not reviewer decisions, and they all arrive at once. The
  learning loop from reviews and the handling of labels that arrive weeks later are not simulated.
- The capacity of 50 per 4-hour shift is an illustration, not a real team's number.
- Timing figures are from one laptop and only indicate scale.

## Scaled down from the design

The public description of this build covers more than this repository runs. Scaled down or
replaced: a daily queue became a 4-hour shift queue because the data covers two days; the
reviewer-friendly features became the dataset's anonymised components plus the amount and the
hour of the dataset's clock; XGBoost became LightGBM and the SHAP library became LightGBM's
built-in TreeSHAP contributions; COPOD was dropped and ECOD kept; the label-maturity window and
the retraining loop from reviewer decisions were not built.

## Built on

- Credit card fraud detection dataset, OpenML 1597, https://www.openml.org/d/1597, originally
  published by the Machine Learning Group of the Université Libre de Bruxelles at
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud under the Open Database License (ODbL)
  1.0 for the database and the Database Contents License (DbCL) 1.0 for its contents (OpenML
  lists it as "Public"). Citation: Dal Pozzolo, Caelen, Johnson and Bontempi, Calibrating
  Probability with Undersampling for Unbalanced Classification, CIDM, IEEE, 2015. The data is not
  redistributed here.
- scikit-learn, https://github.com/scikit-learn/scikit-learn, BSD-3-Clause.
- LightGBM, https://github.com/microsoft/LightGBM, MIT.
- PyOD, https://github.com/yzhao062/pyod, BSD-2-Clause.
- NumPy, pandas and SciPy, BSD-3-Clause.
- pytest and Ruff, MIT, for tests and linting.

Licences were read on the source pages on 9 December 2026. See `NOTICE.md` for details.

## Licence

MIT for the code in this repository, see `LICENSE`. The dataset keeps its own licence, listed
above.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
