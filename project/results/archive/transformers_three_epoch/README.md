# Completed transformer experiment

This folder contains imported results from the completed BERT, RoBERTa and DistilBERT notebook: 30 targets, three epochs, 15 CV fits and three final development fits. The source notebook omits execution counts, which remain absent rather than reconstructed.

- `source/02_transformer_models_executed.ipynb`: exact supplied notebook bytes.
- `source/execution_output.txt`: text output from the supplied run.
- `cv_comparison_mean_std.csv`, `test_comparison.csv`: full-precision values recovered from embedded dataframe metadata and matched to the visible six-decimal cells.
- `<model>/<partition>/per_label_metrics_printed.csv`: original four-decimal printed values and integer supports.
- `training_efficiency_printed.csv`: completed epoch counts, final training losses and rounded PyTorch peak allocated-memory telemetry; elapsed training times are absent.
- `support_validation.csv`: all 30 target names and supports match the current project in test and OOF reports.
- `import_provenance.json`: original source hash, settings, hardware and evidence limitations.

RoBERTa was selected within the transformer experiment using development macro F1. Common-30-label comparisons exclude the unobserved responses::other tag from the traditional macro denominator after checking that it has no predicted positives. No missing row-level predictions, original folds, source-data hashes, AP/AUC metrics or training times are fabricated.
