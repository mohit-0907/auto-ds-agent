# Run report: mpg.csv

_Generated 2026-12-26 18:33 by auto-ds-agent. Narrative by openai:gpt-6.1-sol; every number in it was checked against the run's computed results._

## Summary

The run predicted vehicle fuel efficiency in miles per gallon and recommends Hist Gradient Boosting. Its cross-validation RMSE was 2.814, which is 63.9% lower than the mean-prediction baseline.

## Dataset

398 rows × 9 columns; 0 duplicate rows.

## Task

**regression** · target `mpg` · router confidence 0.99

This was a regression task with mpg as the target, matching the request to predict fuel efficiency. The target is numeric and has 129 distinct values, supporting prediction of a continuous quantity.

## Feature engineering

The feature pipeline dropped the high-cardinality car name column, retained numeric vehicle measurements, cylinders, and model year, and used median replacement for missing or non-finite numeric values. It one-hot encoded origin and added horsepower-to-weight, displacement-per-cylinder, and inverse-weight features while leaving mpg unchanged. The generated feature code passed validation on the first attempt; no fallback was needed.

## Leaderboard

| Rank | Model | RMSE | MAE | R² | Train (s) | Predict (ms/fold) |
|---|---|---|---|---|---|---|
| 1 | Random Forest | 2.774 ± 0.443 | 1.950 ± 0.202 | 0.872 ± 0.028 | 21.92 | 199.0 |
| 2 | LightGBM | 2.792 ± 0.395 | 1.963 ± 0.178 | 0.871 ± 0.024 | 0.80 | 25.6 |
| 3 | **Hist Gradient Boosting** ✅ | 2.814 ± 0.422 | 1.980 ± 0.202 | 0.868 ± 0.029 | 9.59 | 81.7 |
| 4 | XGBoost | 3.021 ± 0.325 | 2.100 ± 0.145 | 0.848 ± 0.026 | 11.53 | 29.8 |
| 5 | Ridge Regression | 3.058 ± 0.362 | 2.255 ± 0.182 | 0.845 ± 0.024 | 0.27 | 9.0 |
| 6 | Dummy (mean) | 7.805 ± 0.463 | 6.538 ± 0.373 | -0.007 ± 0.007 | 0.13 | 13.1 |

## Recommendation

Use Hist Gradient Boosting as the default. Random Forest had a slightly better mean RMSE, but it beat Hist Gradient Boosting on only 3 of 5 shared folds, short of the selection rule's required 4 of 5; choosing the simpler model was deliberate, not an error. Ridge Regression is a lower-cost alternative if prediction speed matters more than predictive accuracy: prediction took 9.0 ms per fold versus 81.7 ms for Hist Gradient Boosting, but its RMSE was higher at 3.058. Interpretability was not evaluated, so assess that separately if it is a deployment priority.

## Caveats and next steps

- The dataset contains 398 rows. Validate the recommendation on separate held-out data before deployment.
- Hist Gradient Boosting's RMSE was 2.814 ± 0.422 across folds; the reported mean should not be treated as a guaranteed error on new data.
- The selected model did not have the lowest mean RMSE. If revisiting model selection, retain the shared-fold comparison and the stated consistency rule rather than choosing from mean scores alone.

## Warnings recorded during the run

- Chose Hist Gradient Boosting over Random Forest: Random Forest's better mean rmse (2.7741 vs 2.8137, lower is better) held on only 3 of 5 folds, so the simpler model wins the tie.
