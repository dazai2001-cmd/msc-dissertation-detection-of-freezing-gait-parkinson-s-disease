# DeFOG notebooks

**For classifying annotated events**, start with the [DeFOG event specialist](defog_event_specialist.ipynb). It takes event start and end times from `events.csv`, looks up the task and clinical context, and uses the accelerometer signal during and around each interval to estimate its type. This is an offline classification task, not accelerometer-only detection of unknown episodes.

**For detecting episodes**, see the [dense model](../defog_dense_subject_generalisation.ipynb), [LSTM](../defog_lstm_subject_generalisation.ipynb) and [comparison with TCN](../defog_model_comparison.ipynb). Their episode metrics answer a different question.

## What is the 0.817 result?

The earlier experiment registry lists `frozen_event_specialist_prototype` at **0.8172 mAP**. That entry carries forward a reported value. It does not identify an exact scored checkpoint or fold manifest. It remains a separate historical reference.

Two other saved event-specialist runs have branch-level score files. These are pooled out-of-fold results for the same 91 typed training recordings from 38 subjects. They use **different subject splits**. Neither is a leaderboard score.

| Source of the saved branch | Start Hesitation AP | Turn AP | Walking AP | mAP | Start Hesitation events across folds 0–4 |
|---|---:|---:|---:|---:|---|
| Event-only run, 2026-08-13 | 0.823105 | 0.992248 | 0.643591 | **0.819648** | 1, 1, 2, 2, 1 |
| Event branch of the downloaded Kaggle ensemble | 0.701863 | 0.991211 | 0.588433 | **0.760502** | 1, 4, 0, 0, 2 |

Only seven Start Hesitation events contribute. Two Kaggle folds have none. Do not interpret the difference between these runs as a gain from a model change. The downloaded ensemble's **combined** DeFOG mAP was 0.759247; that is not its event branch alone.

## How to rerun the comparison

In a fresh private Kaggle CPU notebook, attach the [competition data](https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction/data), import the event-specialist notebook and select **Run All**. It checks the training inventory, subject disjointness and event counts, then fits the same classifier on both saved split assignments. It scores 100 Hz rows where both Valid and Task are true. It does not use the competition test set or submit anything.

The standalone extraction has not been executed end to end. It includes no trained checkpoint or saved output cells. Check the generated `defog-event-review/event_specialist_pooled.csv`, fold table and plot against the historical numbers above. Differences can arise from library versions or changes in preprocessing. The event-only manifest records scikit-learn 1.8.0, NumPy 1.26.4 and pandas 3.0.1.

## Related code

- [Original multi-branch ensemble](../kaggle_fog_evidence_weighted_winning_ensemble.ipynb): includes both domains and optional neural training.
- [Archived mixed-domain ablation](archive/kaggle_fog_full_method_ablation.ipynb): experimental comparisons, default smoke profile.
- [Archived inference V4.3](archive/kaggle_fog_inference_only_v4.ipynb): requires separate private TDCS weights. A fallback CSV is possible; inspect the diagnostics. Its presence does not establish inference success.

The two archives are source-only copies, not verified submissions. The original saved metrics came from `branch_oof_metrics.csv`, `event_specialist_fold_counts.csv` and `evidence_weighted_oof_metrics.csv` under `results/kaggle_fog_evidence_weighted/competition` and `kaggle-output/fog-evidence-weighted/competition`. The prototype entry came from `results/tdcs_oof_postprocess/experiment_registry.csv`. Raw data, private weights, full fold manifests, cached features and per-record predictions are not included.
