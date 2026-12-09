from pathlib import Path
import time
import pandas as pd
from backend import utils
ROOT = utils.ROOT
FEATURES = utils.FEATURES
metrics = utils.load_metrics()
threshold = metrics['threshold']
sample = pd.read_csv(ROOT/'data/sample_transactions.csv')
bench = pd.read_csv(ROOT/'models/benchmark.csv')
import gradio as gr
import tempfile

# All callbacks use the actual trained model, not placeholder predictions.
demo_sample = sample.reset_index(drop=True)
choices = [f"Transaction {i+1:03d} | Amount ${row.Amount:,.2f}" for i,row in demo_sample.iterrows()]
choice_index = {label:i for i,label in enumerate(choices)}

def scan_one(choice, cutoff):
    row = demo_sample.iloc[choice_index[choice]]
    result = utils.predict_transaction(row, float(cutoff)/100)
    actual = 'Fraud' if row.Class == 1 else 'Legitimate'
    return (f"### {result['status']}\n**Model score:** {result['fraud_score']:.2f}/100  \n**Decision threshold:** {cutoff:.2f}/100  \n**Historical label:** {actual}  \n**Amount:** ${row.Amount:,.2f}", row[FEATURES].to_frame('Value').reset_index().rename(columns={'index':'Feature'}))

def scan_batch(upload, cutoff):
    if not upload:
        raise gr.Error('Upload a CSV file first.')
    output = Path(tempfile.mkdtemp(prefix='fraudshield_'))/'fraud_predictions.csv'
    total = flagged = 0
    preview = []
    start = time.perf_counter()
    try:
        for chunk in pd.read_csv(upload, chunksize=10000):
            if chunk.empty: continue
            result = utils.predict_batch(chunk, float(cutoff)/100)
            result.to_csv(output, mode='a' if total else 'w', header=not total, index=False)
            if total < 100: preview.append(result.head(100-total))
            total += len(result)
            flagged += int(result.prediction.sum())
        if not total: raise ValueError('CSV contains no transactions.')
    except Exception as exc:
        output.unlink(missing_ok=True)
        raise gr.Error(str(exc)) from exc
    elapsed = time.perf_counter()-start
    return (f"### Batch complete\n**Processed:** {total:,} | **Flagged:** {flagged:,} | **Likely legitimate:** {total-flagged:,}\n\n**Elapsed:** {elapsed:.2f} seconds. Preview shows up to 100 rows; download contains all results.", pd.concat(preview,ignore_index=True), str(output))

css = (Path(__file__).with_name('styles.css')).read_text()
with gr.Blocks(title='FraudShield AI', theme=gr.themes.Soft(primary_hue='teal', secondary_hue='slate'), css=css) as app:
    gr.Markdown('# FraudShield AI\nDetect smarter. Protect faster. | Financial transaction risk analysis', elem_id='hero')
    gr.Markdown('Research prototype • Historical anonymized data • Scores are not calibrated probabilities. Flags require human review.')
    with gr.Tab('Dashboard'):
        gr.Markdown(f"## Dataset overview\n**Transactions:** {metrics['dataset_rows']:,} | **Known fraud:** {metrics['dataset_fraud']:,} | **Legitimate:** {metrics['dataset_rows']-metrics['dataset_fraud']:,} | **Fraud rate:** {metrics['dataset_fraud']/metrics['dataset_rows']:.3%}")
        gr.Image(value=str(ROOT/'assets/eda.png'), label='Historical transaction analytics', interactive=False)
        gr.Markdown('The dashboard describes the original dataset, not live banking activity.')
    with gr.Tab('Transaction Scanner'):
        gr.Markdown('## Inspect a held-out transaction\nSelect a sample and compare the model prediction with its historical label. The demo sample deliberately includes extra fraud cases.')
        choice = gr.Dropdown(choices=choices, value=choices[0], label='Transaction')
        cutoff = gr.Slider(0,100,value=threshold*100,step=0.01,label='Decision threshold (0–100)')
        scan = gr.Button('Analyze transaction', variant='primary')
        report = gr.Markdown()
        detail = gr.Dataframe(label='Input features', interactive=False)
        scan.click(scan_one,[choice,cutoff],[report,detail])
    with gr.Tab('Batch Analysis'):
        gr.Markdown('## Upload transaction CSV\nRequired columns: Time, V1–V28, Amount. Class is optional and never used as an input. Files are processed in 10,000-row chunks.')
        gr.File(value=str(ROOT/'data/sample_transactions.csv'),label='Download demo CSV',interactive=False)
        upload = gr.File(label='Upload CSV',file_types=['.csv'],type='filepath')
        batch_cutoff = gr.Slider(0,100,value=threshold*100,step=0.01,label='Decision threshold (0–100)')
        run = gr.Button('Analyze batch',variant='primary')
        batch_report = gr.Markdown()
        table = gr.Dataframe(label='Prediction preview',interactive=False)
        download = gr.File(label='Download full predictions',interactive=False)
        run.click(scan_batch,[upload,batch_cutoff],[batch_report,table,download])
    with gr.Tab('Model Intelligence'):
        gr.Markdown('## Held-out test performance\n'+' | '.join(f"**{label}:** {metrics[key]:.4f}" for label,key in [('Precision','precision'),('Recall','recall'),('F1','f1'),('ROC-AUC','roc_auc'),('Average precision','average_precision')]))
        gr.Markdown(f"Test rows: {metrics['test_rows']:,} • Test fraud cases: {metrics['test_fraud']} • Validation-selected threshold: {threshold*100:.2f}/100. Metrics remain fixed when UI thresholds change.")
        gr.Image(value=str(ROOT/'assets/evaluation.png'),label='Evaluation curves and confusion matrix',interactive=False)
        gr.Image(value=str(ROOT/'assets/importance.png'),label='Global feature importance',interactive=False)
        gr.Markdown('## Scalability benchmark\nMedian warmed-up in-memory inference time, three runs per size. Not a distributed-system benchmark.')
        gr.Dataframe(value=bench.round(3),interactive=False)
        gr.Image(value=str(ROOT/'assets/benchmark.png'),label='Processing time versus rows',interactive=False)

if __name__ == '__main__':
    app.queue(default_concurrency_limit=1).launch(share=False, allowed_paths=[str(ROOT/'assets'), str(ROOT/'data/sample_transactions.csv')])
