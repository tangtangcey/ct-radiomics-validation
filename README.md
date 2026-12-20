# CT radiomics validation across two simulated sites

**Ce Wang** · Python · scikit-learn

How well does a model trained at one hospital perform at another? This example follows a logistic regression model from nested cross-validation at site A to testing at site B. It then tracks when two simulated readers change their decisions after seeing a model prediction.

**All measurements, labels and reader decisions are synthetic.** This AI-assisted demonstration starts with simulated feature tables and uses no clinical records or CT images.

[Run the example](ct-radiomics-validation/README.md#run-the-example) · [View the Python code](ct-radiomics-validation/run_demo.py) · [Inspect the results](ct-radiomics-validation/example/metrics.json)

![ROC curves and calibration at two simulated sites, with counts of decisions that changed from wrong to right or right to wrong](ct-radiomics-validation/example/validation.png)

## What the simulation shows

At site B, the model achieved a ROC AUC of **0.849** across 180 cases. Its mean predicted probability was **68.6%**, while **51.7%** of cases were positive. The model ranked cases well but overestimated risk on average.

When a reader disagreed with the model, the simulation gave the reader a 40% chance of adopting its prediction. Reader A corrected 12 errors and introduced 15 new ones. Reader B corrected 8 and introduced 19. These counts depend on the simulation rules and cannot establish how radiologists would respond in practice.

## Explore the analysis

| Step | Implementation |
|---|---|
| [Prepare cases](ct-radiomics-validation/radiomics_demo/cohorts.py) | Average two simulated nodes per case before splitting and check for overlap between sites. |
| [Train the model](ct-radiomics-validation/radiomics_demo/model.py) | Fit preprocessing and feature selection within each training fold. Tune regularization using only site A. |
| [Compare reader decisions](ct-radiomics-validation/radiomics_demo/readers.py) | Count changes in both directions on the same cases and apply an exact McNemar test. |
| [Check the workflow](ct-radiomics-validation/tests/test_demo.py) | Test case alignment, fold coverage, probability metrics and paired outcomes. |

To reproduce the figure from the repository root, run `cd ct-radiomics-validation` and follow the [setup and test instructions](ct-radiomics-validation/README.md#run-the-example).
