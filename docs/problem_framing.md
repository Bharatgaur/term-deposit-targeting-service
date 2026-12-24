# Term-deposit targeting: problem framing, leakage review and split

**Status:** draft from P2-01. Numbers come from `bank-additional-full.csv` (UCI Bank Marketing, CC BY 4.0; Moro, Rita and Cortez, 2014).

## Business question

A Portuguese bank phones clients to sell term deposits. Calls cost agent time and only 11.27% of calls succeed (4,640 of 41,188). The model must score every client **before the call**, so the call centre can phone the highest-scoring clients first.

## Output and metrics

- Output: a score for each client (probability of "yes"), and a calling list made of the top k% by score.
- Main metrics: ROC-AUC and lift at the top 10%, 20% and 30% of the list. Lift is judged against the base rate of the same period.
- Accuracy is not used: always answering "no" already gives 88.7%.
- The cost of a call and the value of a subscription are not in the data. Any cost figure used later is an assumption and will be labelled as one.

## Data profile

| Period (from row order) | Rows | Yes rate | euribor3m (mean) |
| --- | --- | --- | --- |
| 2008 (rows 0 to 27,689) | 27,690 | 4.8% | 4.82 |
| 2009 (rows 27,690 to 39,129) | 11,440 | 19.5% | 1.23 |
| 2010 (rows 39,130 to end) | 2,058 | 52.1% | 0.81 |

The file has no year column. The periods come from the month sequence in the file, which is sorted by date (May 2008 to Nov 2010). `unknown` is a category, not a missing value: default 8,597, education 1,731, housing and loan 990 each, job 330, marital 80.

## Leakage review

A column is safe only if its value is known **before** the call is made.

| Column | Known before the call? | Decision |
| --- | --- | --- |
| age, job, marital, education, default, housing, loan | Yes, from bank records | Keep |
| contact | Yes, the channel is chosen before dialling | Keep |
| day_of_week | Yes, the day is planned | Keep |
| month | Yes, but it marks the campaign period | Test in P2-02 |
| duration | **No.** Known only after the call ends | **Drop** |
| campaign | Partly. It counts contacts in this campaign, including the last one | Test in P2-02 |
| pdays, previous, poutcome | Yes, they describe earlier campaigns | Keep (pdays = 999 means never contacted) |
| emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed | Yes, public indicators on the call date | Test in P2-02 |

**Why `duration` is dropped:** calls that ended in "yes" average 553 seconds against 221 seconds for "no". The length of a call is a result of the call, so a model using it would look excellent and be useless when choosing whom to call.

**Why the macro columns need a test:** their ranges differ by year (euribor3m 4.82, 1.23, 0.81), so they can act as a stand-in for "which year is this". P2-02 will compare models with and without them on the validation year.

## Split (decision D-015)

| Part | Data | Use |
| --- | --- | --- |
| Train | 2008, 27,690 rows | Fit models |
| Validation | 2009, 11,440 rows | Choose model, features and threshold |
| Test | 2010, 2,058 rows | Used once at the end, after refitting on 2008 and 2009 |

- No random split. Random mixing would put future rows in training and hide the drift in yes rate.
- 2010 is small and unusual (52.1% yes). Its results will be reported with a confidence interval and as a stress test, not as a guarantee.
- Scores from a model trained on a 4.8% yes rate will be too low in later years, so ranking metrics are used, and probabilities are recalibrated on the validation year if they are shown to users.

## Open items for P2-02

- Compare feature sets: with and without the macro columns, `month` and `campaign`.
- Decide the threshold or the call-list size once a cost assumption is stated.
