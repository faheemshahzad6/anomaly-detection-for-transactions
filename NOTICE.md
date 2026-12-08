# Third-party notices

This repository's own code is under the MIT licence (see `LICENSE`). It uses the following
third-party data and libraries, each under its own licence. Licences were read on the pages
below on 9 December 2026.

## Dataset

**Credit card fraud detection** (OpenML dataset 1597, "creditcard"), 284,807 card transactions
made by European cardholders over two days in September 2013, 492 of them fraud.

- OpenML page: https://www.openml.org/d/1597 (licence field: "Public")
- Original source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, published by the
  Machine Learning Group of the Université Libre de Bruxelles (ULB). Licence as stated there:
  "Database: Open Database, Contents: Database Contents", that is the Open Database License (ODbL)
  1.0 for the database, https://opendatacommons.org/licenses/odbl/1-0/, and the Database Contents
  License (DbCL) 1.0 for its contents, https://opendatacommons.org/licenses/dbcl/1-0/. Both allow
  commercial use with attribution; ODbL asks that a publicly used adapted database is shared
  under the same licence.
- This repository does not redistribute the data. `scripts/prepare_data.py` reads the file that
  the download command in the README fetches from OpenML.
- The dataset authors ask for this citation: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson
  and Gianluca Bontempi. Calibrating Probability with Undersampling for Unbalanced
  Classification. In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
  The dataset was collected during a research collaboration of Worldline and the Machine Learning
  Group of ULB.

## Libraries

| Library | Licence | Link |
|---|---|---|
| scikit-learn (isolation forest, average precision) | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |
| LightGBM (gradient boosting and its TreeSHAP contributions) | MIT | https://github.com/microsoft/LightGBM |
| PyOD (ECOD) | BSD-2-Clause | https://github.com/yzhao062/pyod |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| pandas | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| SciPy | BSD-3-Clause | https://github.com/scipy/scipy |
| pytest (tests only) | MIT | https://github.com/pytest-dev/pytest |
| Ruff (linting only) | MIT | https://github.com/astral-sh/ruff |
