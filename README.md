# FraudShield AI
AI-powered financial fraud detection using XGBoost and Gradio. Research prototype; scores are not calibrated probabilities.

## Setup
From the repository root, use Python 3.11 and run `python -m pip install -r requirements.txt`. Download the [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and extract `creditcard.csv` into `data/`. Run `python -m backend.train_model` to generate model, metrics, charts and demo data. Run `python -m frontend.app` to launch the local UI. If generated artifacts are already present, skip training.

## Structure
`backend/` contains training, evaluation, benchmarking and prediction utilities. `frontend/` contains Gradio callbacks, layout and CSS. Generated artifacts belong in `models/`, `assets/` and `data/`. Do not commit the full dataset.

## Results
Presentation-reported held-out precision 88.71%, recall 77.46%, F1 82.71%, ROC-AUC 0.9684. In-memory inference on 284,807 rows took about 0.80 seconds; not a production or distributed benchmark. Re-run training to reproduce results; timings vary by environment.
