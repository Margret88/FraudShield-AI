from pathlib import Path
import json, time, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve)

from backend import utils
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
for folder in ['data','models','assets']:
    (ROOT/folder).mkdir(parents=True, exist_ok=True)
plt.switch_backend('Agg')

def main():
    FEATURES = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']
    path = ROOT/'data/creditcard.csv'
    if not path.exists():
        raise FileNotFoundError(f'Upload extracted creditcard.csv to {path} then rerun training.')
    df = pd.read_csv(path)
    assert set(FEATURES+['Class']).issubset(df.columns), 'Unexpected dataset schema'
    df = df[FEATURES+['Class']].apply(pd.to_numeric, errors='raise')
    assert np.isfinite(df.to_numpy()).all(), 'Missing or infinite values found'
    assert set(df.Class.unique()) == {0,1}, 'Expected binary labels'
    print('Original shape:', df.shape)
    print(df.Class.value_counts())
    print('Exact duplicate rows:', df.duplicated().sum())
    print(df.head())
    
    fig, ax = plt.subplots(1,2,figsize=(12,4))
    df.Class.value_counts().sort_index().plot.bar(ax=ax[0], logy=True, color=['teal','tomato'])
    ax[0].set(title='Class counts (log scale)', xlabel='Class', ylabel='Transactions')
    sns.histplot(data=df, x=np.log1p(df.Amount), hue='Class', stat='density', common_norm=False, element='step', ax=ax[1])
    ax[1].set(xlabel='log(1 + Amount)', title='Amount distribution by class')
    plt.tight_layout(); fig.savefig(ROOT/'assets/eda.png',dpi=150); plt.close()
    print('Original fraud rate:', df.Class.mean()*100, '%')
    clean = df.drop_duplicates().reset_index(drop=True)
    print('After deduplication:', clean.shape)
    
    X = clean[FEATURES]; y = clean.Class.astype(int)
    X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=.30,stratify=y,random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_temp,y_temp,test_size=.5,stratify=y_temp,random_state=SEED)
    weight = float((y_train==0).sum()/(y_train==1).sum())
    for name, labels in [('Train',y_train),('Validation',y_val),('Test',y_test)]:
        print(name, len(labels), 'fraud:', int(labels.sum()))
    print('Positive class weight:', weight)
    
    model = xgb.XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.1,
        subsample=.8,colsample_bytree=.8,scale_pos_weight=weight,
        tree_method='hist',eval_metric='aucpr',random_state=SEED,n_jobs=2)
    start = time.perf_counter()
    model.fit(X_train,y_train)
    training_seconds = time.perf_counter()-start
    print(f'Training time: {training_seconds:.2f} seconds')
    
    val_scores = model.predict_proba(X_val)[:,1]
    p,r,t = precision_recall_curve(y_val,val_scores)
    f = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    threshold = float(t[np.argmax(f)])
    print('Selected threshold:', threshold, 'Validation F1:', float(f.max()))
    
    scores = model.predict_proba(X_test)[:,1]
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_test,pred,labels=[0,1])
    metrics = dict(accuracy=accuracy_score(y_test,pred),precision=precision_score(y_test,pred,zero_division=0),
        recall=recall_score(y_test,pred,zero_division=0),f1=f1_score(y_test,pred,zero_division=0),
        roc_auc=roc_auc_score(y_test,scores),average_precision=average_precision_score(y_test,scores),
        threshold=threshold,confusion_matrix=cm.tolist(),training_seconds=training_seconds,
        test_rows=len(y_test),test_fraud=int(y_test.sum()),features=FEATURES,xgboost_version=xgb.__version__)
    print(classification_report(y_test,pred,target_names=['Legitimate','Fraud'],zero_division=0))
    print({k:round(v,4) for k,v in metrics.items() if isinstance(v,float)})
    fig,ax=plt.subplots(1,3,figsize=(16,4))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=ax[0],xticklabels=['Legitimate','Fraud'],yticklabels=['Legitimate','Fraud'])
    ax[0].set(title='Confusion matrix',xlabel='Predicted',ylabel='Actual')
    fpr,tpr,_=roc_curve(y_test,scores); ax[1].plot(fpr,tpr); ax[1].plot([0,1],[0,1],'--'); ax[1].set(title='ROC curve',xlabel='False positive rate',ylabel='True positive rate')
    p,r,_=precision_recall_curve(y_test,scores); ax[2].plot(r,p); ax[2].axhline(y_test.mean(),ls='--'); ax[2].set(title='Precision-recall curve',xlabel='Recall',ylabel='Precision')
    plt.tight_layout(); fig.savefig(ROOT/'assets/evaluation.png',dpi=150); plt.close()
    
    importance = pd.Series(model.feature_importances_,index=FEATURES).sort_values(ascending=False)
    metrics['feature_importance'] = {k:float(v) for k,v in importance.items()}
    ax=importance.head(12).sort_values().plot.barh(figsize=(8,5),color='teal',title='Global feature importance')
    ax.set_xlabel('Relative model importance'); plt.tight_layout(); plt.savefig(ROOT/'assets/importance.png',dpi=150); plt.close()
    
    model.save_model(ROOT/'models/fraud_model.json')
    (ROOT/'models/metrics.json').write_text(json.dumps(metrics,indent=2))
    # Held-out demo examples, not used for training. Labels retained for comparison.
    sample = pd.concat([X_test.loc[y_test[y_test==0].sample(100,random_state=SEED).index], X_test.loc[y_test[y_test==1].sample(min(20,int(y_test.sum())),random_state=SEED).index]])
    sample = sample.assign(Class=y_test.loc[sample.index]).sample(frac=1,random_state=SEED)
    sample.to_csv(ROOT/'data/sample_transactions.csv',index=False)
    
    utils.predict_batch(df.head(100))
    results=[]
    for size in [1000,10000,50000,100000,len(df)]:
        batch=df.iloc[:size]
        durations=[]
        for _ in range(3):
            start=time.perf_counter(); out=utils.predict_batch(batch); durations.append(time.perf_counter()-start)
        seconds=float(np.median(durations))
        results.append(dict(rows=size,seconds=seconds,transactions_per_second=size/seconds))
    bench=pd.DataFrame(results); print(bench)
    metrics['benchmark']=results
    metrics['dataset_rows']=len(df); metrics['dataset_fraud']=int(df.Class.sum())
    (ROOT/'models/metrics.json').write_text(json.dumps(metrics,indent=2))
    bench.to_csv(ROOT/'models/benchmark.csv',index=False)
    ax=bench.plot(x='rows',y='seconds',marker='o',title='Batch prediction scalability'); ax.set_ylabel('Median seconds'); plt.tight_layout(); plt.savefig(ROOT/'assets/benchmark.png',dpi=150); plt.close()
    
    # Demonstrate streaming CSV input/output with bounded-size chunks.
    start=time.perf_counter()
    utils.predict_csv(path, ROOT/'data/fraud_predictions.csv',chunksize=10000)
    print('Full CSV processing seconds:',round(time.perf_counter()-start,2))
    print(pd.read_csv(ROOT/'data/fraud_predictions.csv',nrows=5))
    
    result=utils.predict_batch(sample)
    assert len(result)==len(sample)
    assert result.fraud_score.between(0,100).all()
    assert set(result.prediction.unique()).issubset({0,1})
    try:
        utils.predict_batch(sample.drop(columns=['V1']))
    except ValueError:
        print('Missing-column validation passed')
    else:
        raise AssertionError('Expected validation error')
    assert utils.predict_batch(sample,0).prediction.eq(1).all()
    print('Smoke tests passed')

if __name__ == "__main__":
    main()
