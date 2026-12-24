# Term-deposit targeting service

A small machine-learning service that ranks bank clients by how likely they are to say yes to a term-deposit call, so a call centre can phone the most promising clients first. It covers the whole path: a time-based evaluation, experiment tracking, an API with input validation, tests, a Docker image, automatic checks on every push and a live deployment.

**Live demo:** https://term-deposit-targeting-service-887655881501.asia-south2.run.app/docs
This is a public free-tier demo with no login. If nobody has used it for a while, the first request can take several seconds.

## Example

```bash
curl -X POST https://term-deposit-targeting-service-887655881501.asia-south2.run.app/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 40, "job": "admin.", "marital": "married", "education": "university.degree",
       "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
       "month": "may", "day_of_week": "mon", "campaign": 1, "pdays": 999,
       "previous": 0, "poutcome": "nonexistent"}'
```

The answer is `{"score": ...}`. Invalid values (for example age 5 or an unknown job) are rejected with status 422. Each prediction writes one JSON log line with the score, the month and the time taken, and never the client's details.

## Results

Data: UCI Bank Marketing, 41,188 calls from May 2008 to Nov 2010. The data is split by time, not at random, because the yes rate moved from 4.8% (2008) to 19.5% (2009) to 52.1% (2010). A random split would have hidden that.

| Stage | Data | ROC-AUC | Lift, top 20% |
| --- | --- | --- | --- |
| Chosen on validation | trained on 2008, checked on 2009 | 0.703 | 1.97 |
| Final test, used once | trained on 2008 and 2009, tested on 2010 | 0.673 (95% range 0.649 to 0.697) | 1.44 |

The input `duration` (call length) is left out on purpose: it is known only after the call ends. Six models were compared in MLflow; a shallow XGBoost (100 trees, depth 2) without the macro-economic columns did best.

## What I found, including the weak spots

- **Most of the validation score comes from the calendar month.** Without the month the AUC falls to 0.585, and inside a single month the model is only a little better than chance (AUC 0.54 to 0.62).
- **The probabilities are not trustworthy.** The model predicts 6% on average for 2009 when the real rate was 19.5%, and 30% for 2010 against a real 52%. Use the score for ranking, not as a probability.
- **The best call-list length depends on costs that are not in the data.** With an assumed cost of 1 per call and 10 per sale, calling the top 60% captured 81% of the yes answers and about 98% of the best net value. These figures are assumptions, not bank data.

The full write-up is in [`docs/model_card.md`](docs/model_card.md), and the problem framing and leakage review are in [`docs/problem_framing.md`](docs/problem_framing.md).

## Project layout

```
src/data.py            load the data, build the target, split by time
src/model.py           feature handling and the model
src/train.py           refit on 2008 and 2009 and save models/model.joblib
src/api.py             FastAPI service (/health, /predict)
src/baseline.py        logistic regression baseline, logged to MLflow
src/xgb_model.py       XGBoost experiment, logged to MLflow
src/calibration.py     predicted against real yes rate
src/call_list.py       call-list size under assumed costs
src/explain.py         SHAP feature importance
src/final_test.py      the one-time test on 2010
src/within_month.py    ranking quality inside each month
tests/                 API and data tests (pytest)
Dockerfile             image used for the deployment
.github/workflows/     tests and image build on every push
```

## Run it yourself

1. Download `bank-additional-full.csv` from the UCI Bank Marketing page and put it in `data/raw/`.
2. Install: `pip install -r requirements-dev.txt`
3. Train and save the model: `python src/train.py`
4. Start the API: `uvicorn api:app --app-dir src` and open http://127.0.0.1:8000/docs
5. Tests: `pytest` (the three data tests are skipped when the CSV is missing, which is the case in CI)
6. Docker: `docker build -t term-deposit-api .` then `docker run --rm -p 8000:8000 term-deposit-api`
7. Experiments: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Data and licence

Dataset: S. Moro, P. Rita and P. Cortez (2014), Bank Marketing, UCI Machine Learning Repository, licence CC BY 4.0. The raw file is not stored in this repository.

## Limits

One bank, one country and a financial-crisis period. The yes rate changed a lot between years, so the model would need regular refitting and re-checking. The live demo has no login or rate limit (the number of running copies is capped), and it is an example, not a production system.
