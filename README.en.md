# Heart Failure Readmission Prediction

[繁體中文](README.md)

Using 3,000 heart failure patient records to predict readmission within 30 days, and to predict BNP levels.

The dataset comes from the course. It is downloaded on the first run as `D01_heart_failure_readmission_dataset.csv`.

## Run it

Requires Python 3.12, the version used for `requirements.txt`.

```bash
pip install -r requirements.txt
python Heart-Failure-Readmission-Analysis.py
```

Several chart windows pop up while it runs. Close the current one to let the script continue.

The data is split into training and test sets first. Imputation, outlier handling, scaling and feature selection are fitted on the training set only; the test set is just transformed.
