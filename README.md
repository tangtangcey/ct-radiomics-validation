[README.md](https://github.com/user-attachments/files/36602893/README.md)
# CT radiomics validation across two simulated sites

**Ce Wang** · Python · scikit-learn

A model can rank cases well at a second hospital and still overestimate risk. This example follows a logistic regression model from development at site A to evaluation at site B, then tracks which decisions two simulated readers change after seeing the model's prediction.

**All features, labels and reader decisions are synthetic.** This AI-assisted coding example starts with tabular features. It uses no patient records, CT images, trained research models or real reader responses.

![Simulated results showing discrimination, calibration and changes in reader decisions](example/validation.png)

## What changed at site B?

| Evaluation | Cases | ROC AUC | Brier score | Mean predicted probability | Observed positive fraction |
|---|---:|---:|---:|---:|---:|
| A, out-of-fold predictions | 500 | 0.866 | 0.152 | 51.0% | 51.0% |
| B, held-out site | 180 | 0.849 | 0.202 | 68.6% | 51.7% |

At site B, the mean prediction exceeded the observed fraction by about 17 percentage points. The calibration plot shows where the model overpredicted across five equal-frequency bins. The Brier score measures overall probability error.

The simulation shifts the scale and location of three features at site B. The two sites also have different random samples. These numbers describe one run and do not isolate the effect of the shift.

## Which decisions changed?

Each simulated reader first makes independent random errors. When the reader and model disagree, the reader adopts the model's decision 40% of the time. The decision threshold is 0.5.

| Simulated reader | Wrong to right | Right to wrong | Change in accuracy across 180 cases |
|---|---:|---:|---:|
| A | 12 | 15 | −1.7 percentage points |
| B | 8 | 19 | −6.1 percentage points |

For reader A, three additional errors across 180 cases reduced accuracy by 1.7 percentage points. Both readers lost accuracy under this rule. These changes depend on the simulation assumptions and cannot establish how real radiologists would respond.

## Run the example

Tested with Python 3.14.5 on macOS. From the project root on macOS or Linux, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_demo.py
python -m unittest discover -s tests -v
```

The program generates all inputs in memory with fixed random seeds. After installation, it runs offline on a CPU. Compare `results/metrics.json` and `results/validation.png` with the [example report](example/metrics.json) and [figure](example/validation.png). Small numerical differences may occur across platforms.

## How the validation works

1. [Create one row per case](radiomics_demo/cohorts.py). Check node identifiers and labels, then average the two simulated nodes within each case before splitting. Exclude identifiers and verify that the sites share no cases.
2. [Train at site A](radiomics_demo/model.py). In five outer folds, use five inner folds to tune logistic regression regularization by ROC AUC. Each training split fits its own median imputer, scaler, constant and correlated feature filters, and L1 linear SVM feature selector.
3. [Evaluate at site B](run_demo.py). Repeat the search on all of site A. Apply the fitted pipeline to B without tuning, refitting or recalibration.
4. [Compare paired decisions](radiomics_demo/readers.py). Count changes in both directions on the same cases. The JSON report includes an illustrative two-sided exact McNemar test for each reader.
5. [Check the analysis](tests/test_demo.py). Tests cover overlapping cases, label alignment, out-of-fold coverage, training-only preprocessing, probability errors and paired counts.

## Research context

My thoracic imaging research involved study design, image analysis, model development and statistical analysis. I used AI assistance to prepare this separate demonstration of the validation workflow. It does not reproduce the original study code or clinical estimates. It is intended for software review only.
