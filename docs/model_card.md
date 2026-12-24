# Model card: term-deposit call prioritisation

**Status:** working draft. Numbers come from the 2009 validation year unless stated. The 2010 test year was used once, at the end (see Final test).

## What the model does

It gives each client a score before a sales call, so a call centre can phone the highest-scoring clients first. It is a ranking tool. It is not a calculator of exact probabilities (see Calibration).

## Data

UCI Bank Marketing, file `bank-additional-full.csv`, 41,188 calls from a Portuguese bank (May 2008 to Nov 2010). Licence CC BY 4.0; credit: Moro, Rita and Cortez (2014). The file has no year column; years are inferred from the order of the months.

| Part | Rows | Yes rate |
| --- | --- | --- |
| Train (2008) | 27,690 | 4.8% |
| Validation (2009) | 11,440 | 19.5% |
| Test (2010, used once) | 2,058 | 52.1% |

## Model

- Shallow gradient-boosted trees (XGBoost): 100 trees, maximum depth 2, learning rate 0.05.
- 14 input columns: age, job, marital, education, default, housing, loan, contact, month, day_of_week, campaign, pdays, previous, poutcome.
- Removed on purpose: `duration` (call length is known only after the call, so it would leak the answer) and the five macro-economic columns (they track the period, and they made the XGBoost result worse: AUC 0.627 with them against 0.703 without).
- Experiments are logged in MLflow (six runs in the experiment `term-deposit`).

## Results on the validation year (2009)

| Model | ROC-AUC | Lift, top 20% |
| --- | --- | --- |
| Logistic regression, with macro columns | 0.675 | 1.87 |
| Logistic regression, without macro columns | 0.659 | 1.66 |
| XGBoost, 300 trees, depth 4, with macro | 0.605 | 1.52 |
| XGBoost, 300 trees, depth 4, without macro | 0.628 | 1.65 |
| **XGBoost, 100 trees, depth 2, without macro (chosen)** | **0.703** | **1.97** |
| XGBoost, 100 trees, depth 2, with macro | 0.627 | 1.63 |

Lift 1.97 means the top 20% of clients contain about twice the yes rate of the whole year. The model was chosen from six runs on 11,440 rows, so gaps of about 0.01 in AUC should not be trusted.

## Final test on 2010 (used once)

The chosen model was refit on 2008 and 2009 together (39,130 rows) and scored on 2010 a single time. Nothing was changed after seeing this result.

| Measure | Result |
| --- | --- |
| Rows and yes rate | 2,058 rows, 52.1% yes |
| ROC-AUC | 0.673 (95% range from 1,000 bootstrap resamples: 0.649 to 0.697) |
| Lift, top 20% | 1.44 (the highest possible lift at a 52.1% yes rate is 1.92) |
| Average predicted score against real yes rate | 29.5% against 52.1% |

The ranking quality is close to what the validation year showed (AUC 0.703), but the probabilities are far too low again, because the yes rate kept rising. 2010 is a small, unusual year, so it is a stress test and not a promise for other periods.

## An important caveat: most of the score comes from the month

- Without the `month` column the validation AUC falls from 0.703 to 0.585 (lift 1.36).
- Inside a single month the model ranks clients only slightly better than chance: AUC between 0.54 and 0.62 (April 0.617, May 0.566, August 0.545). Models with and without `month` behave about the same inside a month.
- In practice this means the headline AUC mostly reflects which months had high or low yes rates. Choosing clients inside one campaign month is a much harder task, and the model is only a little better than random at it.
- SHAP shows the model leaning on `month = October`, learned from only 67 October rows in 2008 (62.7% yes). The SHAP values were checked: they add back to the model score with a gap of about 0.000001.

## Calibration

- The model was trained on a year with 4.8% yes. On 2009 it predicts 6.2% on average, while the real rate is 19.5%.
- Ranking holds: from the lowest to the highest tenth of scores, the real yes rate rises from 5.9% to 40.2%.
- An isotonic correction fitted on the first half of 2009 moved the average prediction on the second half from 8.0% to 16.9%, against a real 25.2%. It helps but does not catch up, because the yes rate kept rising inside 2009.
- Use the scores for ranking only. If probabilities must be shown, refit the correction on recent data regularly.

## Call-list size (assumed costs, not bank data)

With an assumed cost of 1 unit per call and 10 units of value per subscription, on the 2009 validation year:

| Share of clients called | Calls | Yes | Net value |
| --- | --- | --- | --- |
| 20% | 2,288 | 880 | 6,512 |
| 60% | 6,864 | 1,814 | 11,276 |
| 80% | 9,152 | 2,060 | 11,448 |
| 100% | 11,440 | 2,228 | 10,840 |

Calling the top 60% reaches 81% of the yes answers and about 98% of the best net value. These values depend on the assumed cost and value and on the high yes rate of 2009; with a lower yes rate or a lower value the best list is much shorter. A bank should rerun this with its own numbers.

## Limits

- One bank, one country, 2008 to 2010, and a financial crisis period. The yes rate moved from 4.8% to 52.1% across the three years, so the model should be refit and re-checked often.
- The 2010 test year is small (2,058 rows) and unusual (52% yes). It was used once, with a confidence interval, as a stress test.
- No real cost or revenue data. All money figures are assumptions.
- Not a basis for deciding anything about an individual client beyond who to call first.
