# Healthcare Claims Cost Predictor
 
An end-to-end machine learning system that predicts which health-plan members are likely to cost the plan more than **$25,000** in plan-paid claims during a year, deployed as a public REST API.
 
**Live API:** https://claims-cost-predictor.onrender.com/docs
 
Built by **Geofrey Macharia Nyakairu** as part of the Open Avenues Build Fellowship project *Predicting High-Cost Healthcare Members: An End-to-End MLOps Project* (DREAM Venture Labs, Fall 2026), led by Siva Karthik Ramesh.
 
🎓 **Certificate:** I completed the project and received a certificate of completion. [View certificate](LINK-TO-CERTIFICATE)
 
The data is entirely synthetic. No real patients and no protected health information are used, which is why this repository can be public.
 
---
 
## Table of contents
 
1. [The problem](#the-problem)
2. [Results](#results)
3. [How the project is organized](#how-the-project-is-organized)
4. [Week-by-week summary](#week-by-week-summary)
5. [Running it locally](#running-it-locally)
6. [Using the live API](#using-the-api)
7. [Deployment](#deployment)
8. [Limits and next steps](#limits-and-next-steps)
9. [What I learned](#what-i-learned)
---
 
## The problem
 
A small group of members drives most of a health plan's spending: in this data, the top 20% of members account for about 49% of costs. The model is built for a **care-management team**, nurses who call high-risk members early. Calls cost money and nurses are limited, so the model ranks members by risk and a threshold decides who gets a call.
 
Only about 6% of members are high-cost, so accuracy is misleading here. A model that predicts "nobody is high-cost" would be 94% accurate and useless. I measured the model with ROC-AUC, precision and recall instead.
 
---
 
## Results
 
| Measure | Result |
|---|---|
| ROC-AUC on 400 held-out members | **0.97** |
| ROC-AUC before removing leaky features | 1.0 (a warning sign, not a success) |
| Recall on high-cost members at the 0.5 default | 0.88 |
| Chosen threshold (care management) | **0.35** |
| Fairness, sex (80% rule) | 0.824, pass |
| Fairness, age bucket (80% rule) | 0.386, fail, mostly from real differences in risk |
| Automated tests | 73 passing |
 
**Model:** a scikit-learn pipeline (scaling, one-hot encoding and a random forest with balanced class weights).
 
**Final features:** `age_bucket`, `sex`, `region`, `medical_claims`, `pharmacy_claims`, `specialty_drug_fills`, `unique_diagnosis_codes`, `inpatient_claims`.
 
---
 
## How the project is organized
 
Each stage of the project lives in its own file, with its own tests.
 
| File | What it does |
|---|---|
| `generate_claims_data.py` | Generates the synthetic members and claims from a seed |
| `notebooks/week-02-eda.ipynb` | Explores the data before modeling |
| `features.py` | Builds one row per member from approved claims and records the feature audit |
| `train.py` | Splits the data, trains the pipeline and saves `model.joblib` |
| `evaluate.py` | Rebuilds the test set, sweeps thresholds and prices the operating point |
| `fairness.py` | Audits results by sex and age, and compares a model trained without them |
| `app/schemas.py` | Defines valid input and output for the API |
| `app/main.py` | Serves predictions with FastAPI |
| `tests/` | Checks every stage; GitHub Actions runs them on every push |
| `render.yaml` | Deployment settings for Render |
 
---
 
## Week-by-week summary
 
| Week | Topic | What I did | Result |
|---|---|---|---|
| 1 | Setup | Set up the repo, virtual environment and GitHub Actions | Tests run on every push |
| 2 | Understanding the data | Explored 2,000 members and 21,350 claims | Chose AUC, precision and recall over accuracy |
| 3 | Features | Rolled claims up to one row per member; audited every column | Found dollar columns that restate the label |
| 4 | Training | Trained a random forest; removed leaky and duplicate columns | Honest AUC of 0.97 |
| 5 | Evaluation | Swept thresholds and priced each one ($250 per call, $4,000 per catch) | Chose 0.35 for care management |
| 6 | Fairness | Applied the 80% rule; retrained without sex and age | Sex passes; age fails; claim counts act as a proxy for age |
| 7 | Deployment | Built a FastAPI service and deployed it to Render | Live API with input validation |
| 8 | Presentation | Presented the project and its decisions | Certificate of completion |
 
---
 
## Running it locally
 
Requires **Python 3.11**.
 
```bash
git clone https://github.com/GeofreyMacharia/claims-cost-predictor.git
cd claims-cost-predictor
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
 
python generate_claims_data.py     # create the synthetic data
python train.py                    # train and save model.joblib
pytest -v                          # run all tests
uvicorn app.main:app --reload --port 8000
```
 
Then open http://localhost:8000/docs.
 
---
 
## Using the API
 
| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | Reports whether the model loaded |
| `/predict` | POST | Scores one member |
| `/docs` | GET | Interactive documentation |
 
Example request:
 
```bash
curl -X POST https://claims-cost-predictor.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age_bucket": "50-59",
    "sex": "F",
    "region": "Northeast",
    "medical_claims": 14,
    "pharmacy_claims": 4,
    "specialty_drug_fills": 2,
    "unique_diagnosis_codes": 7,
    "inpatient_claims": 1
  }'
```
 
Example response:
 
```json
{
  "is_high_cost": true,
  "probability": 0.6123,
  "threshold_dollars": 25000
}
```
 
Invalid input, such as an unknown region or a negative claim count, is rejected with a `422` error before it reaches the model.
 
The service runs on Render's free tier, which sleeps after a period of inactivity. The first request after a break can take up to a minute.
 
---
 
## Deployment
 
The API is hosted on **Render** and redeploys automatically on every push to `main`.
 
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health check:** `/health`
Two lessons from deploying:
 
- **Pin the Python version.** Render defaults to a newer Python, which forced packages to build from source and failed. A `.python-version` file set to `3.11.9` fixed it.
- **Pin library versions.** The model must be loaded with the same scikit-learn version it was trained with, or predictions can silently change.
---
 
## Limits and next steps
 
- Features and the label come from the same year. In production, I would build features from last year's claims to predict the coming year.
- The data is synthetic, so the model needs retesting on real claims.
- Fairness rates include training rows, so the absolute numbers are optimistic.
- In production I would score all members at the start of each year, retrain on a schedule, monitor data drift, real outcomes and fairness, and protect health data under HIPAA.
---
 
## What I learned
 
A perfect score is a question, not an answer. The checks that mattered most were the questions around the model: is this feature known in advance, what does a mistake cost, and who does the model get wrong? Answering those turned a good-looking model into one I can defend.
 
---
 
## Acknowledgements
 
Thanks to Siva Karthik Ramesh for the starter project and guidance, to yvemak7 for code reviews, and to Open Avenues Foundation and DREAM Venture Labs for the fellowship.
 
