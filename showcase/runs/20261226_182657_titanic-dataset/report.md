# Run report: Titanic-Dataset.csv

_Generated 2026-12-26 18:29 by auto-ds-agent. Narrative by openai:gpt-6.1-sol; every number in it was checked against the run's computed results._

## Summary

The run predicted passenger survival and recommends Hist Gradient Boosting. Its cross-validated ROC-AUC was 0.880, which is 0.380 higher than the class-prior baseline.

## Dataset

891 rows × 12 columns; 0 duplicate rows.

## Task

**binary_classification** · target `Survived` · router confidence 0.99

This was a binary classification task targeting Survived, matching the request to predict which passengers survived. The target contains only 0 and 1 and has no missing values, supporting the task decision.

## Feature engineering

The validated pipeline dropped PassengerId, raw Name, and Ticket; imputed numeric values; one-hot encoded small categorical columns; and frequency-encoded larger categorical columns such as Cabin. It also derived family size, passenger title, and cabin deck. The initial attempt failed because a wrapper redefined the feature function and removed the last passenger, changing the row count from 891 to 890. The corrected version defined the function only once and preserved the complete original index and unchanged target; it passed validation.

## Leaderboard

| Rank | Model | ROC-AUC | accuracy | precision | recall | Train (s) | Predict (ms/fold) |
|---|---|---|---|---|---|---|---|
| 1 | **Hist Gradient Boosting** ✅ | 0.880 ± 0.024 | 0.843 ± 0.019 | 0.826 ± 0.024 | 0.749 ± 0.034 | 11.88 | 52.4 |
| 2 | LightGBM | 0.878 ± 0.023 | 0.829 ± 0.022 | 0.792 ± 0.036 | 0.754 ± 0.025 | 4.28 | 199.1 |
| 3 | XGBoost | 0.874 ± 0.023 | 0.826 ± 0.027 | 0.790 ± 0.045 | 0.746 ± 0.031 | 16.41 | 401.9 |
| 4 | Logistic Regression | 0.873 ± 0.025 | 0.828 ± 0.016 | 0.784 ± 0.019 | 0.763 ± 0.038 | 0.29 | 41.5 |
| 5 | Random Forest | 0.871 ± 0.027 | 0.810 ± 0.020 | 0.766 ± 0.038 | 0.731 ± 0.027 | 17.31 | 488.9 |
| 6 | Dummy (class priors) | 0.500 ± 0.000 | 0.616 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.03 | 33.8 |

## Recommendation

Use Hist Gradient Boosting, the model chosen by the selection rule, with ROC-AUC 0.880 ± 0.024. It outperformed Logistic Regression on 4 of 5 shared folds, supporting the choice beyond its higher mean score. The prediction-cost trade-off is 52.4 ms per fold versus 41.5 ms for Logistic Regression, or 1.3× as long. Logistic Regression remains an alternative if prediction cost takes priority; interpretability was not assessed in the supplied results.

## Caveats and next steps

- Performance was measured using 5-fold cross-validation. Confirm the result on a separate held-out dataset before deployment.
- The lead over LightGBM was narrow: Hist Gradient Boosting was better on 3 of 5 folds. Do not treat its top mean as uniform superiority.
- Prediction timing was reported per fold. Benchmark the chosen model under the intended serving conditions before making latency commitments.
- No warnings were recorded. Retain the validated feature code and its row-count, index, and target-preservation checks when rerunning the pipeline.
