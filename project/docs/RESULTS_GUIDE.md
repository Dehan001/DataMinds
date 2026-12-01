# Results guide

Run `python scripts/show_results.py` for the primary nine-model table and documented inferences. Source values come directly from the two selected completed 30-target notebooks. Macro F1 averages tag-level F1; micro F1 pools positive-decision counts. Exact match requires every tag to match. Hamming loss divides incorrect decisions by posts times 30. Fold SD describes variation, not a confidence interval.

The master taxonomy has 31 tags, but the unobserved responses::other target is omitted from both primary classifier runs. No denominator conversion is needed. The earlier 31-tag baseline results remain separately labeled and verified; their values are not substituted for the new baseline run.

Summary precision is six printed decimals; per-tag report precision is four. Original notebook bytes, execution counts, memory telemetry and Papermill durations are preserved. Original prediction CSVs, source-data hashes and folds were absent, so primary result import is distinct from the historical twelve-table prediction audit.
