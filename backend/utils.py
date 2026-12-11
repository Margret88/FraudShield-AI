from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']
@lru_cache(maxsize=1)
def load_model():
    model = XGBClassifier()
    model.load_model(ROOT/'models/fraud_model.json')
    return model

def load_metrics():
    return json.loads((ROOT/'models/metrics.json').read_text())

def load_dataset():
    path = ROOT/'data/creditcard.csv'
    return pd.read_csv(path if path.exists() else ROOT/'data/sample_transactions.csv')

def predict_batch(data, threshold=None):
    if threshold is None: threshold = load_metrics()['threshold']
    if not 0 <= threshold <= 1: raise ValueError('Threshold must be between 0 and 1')
    missing = [f for f in FEATURES if f not in data.columns]
    if missing: raise ValueError(f'Missing columns: {missing}')
    if data.empty: raise ValueError('No transactions supplied')
    X = data[FEATURES].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(X.to_numpy()).all(): raise ValueError('Missing or infinite feature values')
    scores = load_model().predict_proba(X)[:,1]
    result = data.copy()
    result['fraud_score'] = scores*100
    result['prediction'] = (scores >= threshold).astype(int)
    result['status'] = np.where(result.prediction==1,'Potential fraud','Likely legitimate')
    return result

def predict_transaction(transaction, threshold=None):
    return predict_batch(pd.DataFrame([dict(transaction)]),threshold).iloc[0].to_dict()

def predict_csv(input_path, output_path, threshold=None, chunksize=10000):
    if Path(input_path).resolve() == Path(output_path).resolve(): raise ValueError('Use different input and output paths')
    first = True
    for chunk in pd.read_csv(input_path,chunksize=chunksize):
        result = predict_batch(chunk,threshold)
        result.to_csv(output_path,mode='w' if first else 'a',header=first,index=False)
        first = False
