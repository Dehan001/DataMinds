# Results

The primary comparison is `verification/combined_model_comparison_30.csv`, imported from the two selected completed model notebooks. `traditional_completed/` holds the six-baseline run; `transformers/` holds the ten-epoch encoder run. Source notebook bytes, printed precision, reports, support checks and timing metadata are retained in their source/provenance folders.

`traditional/` contains a separate earlier 31-target experiment. Its saved predictions are independently recomputed into `verification/verified_model_comparison.csv` and `metrics_verification.csv`; those scores are historical and are not the primary baseline values. The earlier three-epoch transformer run is under `archive/transformers_three_epoch/`.

Agreement, EDA and RQ1 folders contain their actual corpus analyses. Current status is recorded in execution_status.json. Inferences and evidence limits are in verification/inferences.txt and the framework report.
