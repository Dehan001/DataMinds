"""Framework and results narrative grounded in the two selected completed runs."""
import json
import pandas as pd


def build_report_markdown(root, table, plot):
    """Build the report from primary notebook output and separate audit evidence."""
    combined = pd.read_csv(root / "results/verification/combined_model_comparison_30.csv")
    traditional = pd.read_csv(root / "results/traditional_completed/test_comparison.csv")
    transformers = pd.read_csv(root / "results/transformers/test_comparison.csv")
    t_run = json.loads((root / "results/traditional_completed/import_provenance.json").read_text())
    r_run = json.loads((root / "results/transformers/import_provenance.json").read_text())
    record = json.loads((root / "results/verification/execution_record.json").read_text())
    status = json.loads((root / "results/execution_status.json").read_text())
    agreement = pd.read_csv(root / "results/agreement/human_agreement/multilabel_summary.csv")
    prevalence = pd.read_csv(root / "results/rq1/01_prevalence_by_group.csv")
    regression = pd.read_csv(root / "results/rq1/02_multinomial_relative_risk_ratios.csv")
    memory = pd.read_csv(root / "results/transformers/training_efficiency_printed.csv")
    plot(combined)
    comparison = table(["Model", "Dev macro F1", "Fold SD", "Test macro F1", "Test micro F1"],
        [[r.model, f"{r.cv_macro_f1_30:.4f}", f"{r.cv_macro_f1_sd_30:.4f}", f"{r.test_macro_f1_30:.4f}", f"{r.test_micro_f1:.4f}"] for r in combined.itertuples()])
    agreement_table = table(["Tag family", "Exact-set agreement range", "Mean defined tag-kappa range"],
        [[field.title(), f"{s.exact_set_agreement_pct.min():.1f}-{s.exact_set_agreement_pct.max():.1f}%",
          f"{s.macro_mean_label_kappa.min():.3f}-{s.macro_mean_label_kappa.max():.3f}"] for field, s in agreement.groupby("field", sort=False)])
    profiles = []
    for field, sub in prevalence.groupby("field", sort=False):
        r = sub.sort_values("total_n", ascending=False).iloc[0]
        profiles.append([field.title(), r.tag, int(r.total_n), f"{r.total_pct:.1f}%"])
    profile_table = table(["Family", "Most prevalent tag", "Posts", "Share"], profiles)
    adjusted = []
    for outcome in ["TBe only", "PBu only", "Both"]:
        sub = regression[(regression.outcome == outcome) & regression.field.ne("control")].sort_values("q_fdr").head(2)
        for r in sub.itertuples():
            adjusted.append([outcome, r.tag, f"{r.RRR:.2f}", f"{r.CI95_low:.2f}-{r.CI95_high:.2f}", f"{r.q_fdr:.2g}"])
    adjusted_table = table(["Group vs Neither", "Tag", "RRR", "95% CI", "FDR q"], adjusted)
    metrics_table = table(["Transformer", "Macro precision", "Macro recall", "Hamming loss", "Exact match"],
        [[r.model, f"{r.precision_macro:.4f}", f"{r.recall_macro:.4f}", f"{r.hamming_loss:.4f}", f"{100*r.exact_match_accuracy:.2f}%"] for r in transformers.itertuples()])
    memory_table = table(["Transformer", "Fits", "Epochs per fit", "Largest printed CUDA allocated peak"],
        [[model, len(sub), 10, f"{sub.peak_cuda_allocated_gib_printed.max():.2f} GiB"] for model, sub in memory.groupby("model", sort=False)])
    timing_table = table(["Selected notebook stage", "Traditional seconds", "Transformer seconds"], [
        ["Whole notebook", f"{t_run['original_notebook_elapsed_seconds']:.2f}", f"{r_run['original_notebook_elapsed_seconds']:.2f}"],
        ["Development CV cell", f"{t_run['original_cell_elapsed_seconds']['10']:.2f}", f"{r_run['original_cell_elapsed_seconds']['12']:.2f}"],
        ["Final fit and test cell", f"{t_run['original_cell_elapsed_seconds']['12']:.2f}", f"{r_run['original_cell_elapsed_seconds']['14']:.2f}"],
    ])
    completed = [(name, value) for name, value in status.items() if value.get("status") == "completed" and "elapsed_seconds" in value]
    local_timings = table(["Local analysis", "Elapsed seconds"],
        [[name.split("_",1)[0] + " " + name.split("_",1)[1].replace(".ipynb", ""), f"{value['elapsed_seconds']:.2f}"] for name,value in completed])
    prompt = (root / "docs/prompts/benchmark_prompt.txt").read_text().split("\nTAG DEFINITIONS:\n")[0].strip()
    inferences = (root / "results/verification/inferences.txt").read_text().strip()
    return f'''# MindMiner
## Framework, Results, Inferences, and Computational Efficiency

DataMinds | Completed experiment submission

## 1. Task and principal findings

MindMiner predicts stressors, interpersonal relationships, expressed emotions and behavioral responses from social media text. Several tags can be present in one post, so each target receives an independent binary decision.

The primary comparison uses the two selected completed notebooks: six traditional baselines and three transformer models. Both predict the same 30 targets. RoBERTa leads the transformer development comparison with macro F1 0.5970, fold SD 0.0105. Its test macro F1 is 0.6319 and micro F1 is 0.6985. Logistic Regression leads the traditional development comparison and achieves test macro F1 0.4869 and micro F1 0.6184.

The nine-model ranking is a descriptive comparison of the recorded runs. Each source notebook selects its candidate by development macro F1. Original printed results and execution counts are retained; no new local fitting run is claimed. These values measure agreement with supplied references rather than clinical validity.

## 2. Overall framework

{table(["Stage", "Operation", "Output or scope"], [
    ["Source", "Read reference workbook and independent human worksheets", "3,522 reference rows; 300 posts in each human sheet"],
    ["Validation", "Preserve IDs, original partitions and annotation provenance", "11-column modeling export; 31 declared codebook tags"],
    ["Deduplication", "Remove consistent repeated texts; preserve test copies", "3,519 unique posts"],
    ["Agreement", "Align by post ID; calculate kappa and set agreement", "Human/human and human/Qwen comparisons"],
    ["RQ1", "Group prevalence and adjusted nominal regression", "Corpus-level associations across four TBe/PBu groups"],
    ["Classification", "Fold-local TF-IDF or pretrained encoder fine-tuning", "30 observed target tags; text_clean is the only feature"],
    ["Development", "Five-fold multilabel stratification and fixed settings", "2,462 development posts; mean macro F1 selects within family"],
    ["Test", "Refit each predeclared model on development; report test", "1,057 held-out test posts"],
    ["Prompted branch", "Codebook-based zero-shot instructions and JSON output", "Annotation program plus separately documented local-model benchmark"],
    ["Interpretation", "Compare aggregate, field, label and subgroup evidence", "Executed notebooks, result tables, documented Python and PDFs"],
])}

Only `text_clean` is a tag-classification input. Tag columns supply references. The original `belong`, `burden` and `group` values support fold balancing, subgroup reporting and RQ1 analysis; they are excluded from text features and prompted-model input.

The worksheet name `ground_truth` identifies the supplied storage location. It does not establish an independently adjudicated human gold standard. Qwen annotations, independent human annotations and original TBe/PBu metadata have distinct provenance.

## 3. Data, taxonomy and preprocessing

The source workbook contains 3,522 rows: 1,972 train, 493 validation and 1,057 test. The shared loader removes three consistent duplicate texts. The retained development set contains 1,969 train plus 493 validation posts; test retains 1,057. The selected source notebooks print these same counts.

{table(["Family", "Declared tags", "Codebook vocabulary"], [
    ["Stressors", "10", "family conflict; breakup or romance; social isolation; financial; study; work; health; grief; abuse; other"],
    ["Relationships", "7", "partner; family; friend; peer; workplace; community; other"],
    ["Emotions", "8", "loneliness; guilt; shame; sadness; anxiety; anger; hopelessness; other"],
    ["Responses", "6", "advice seeking; emotional support seeking; professional help; withdrawal; positive coping; other"],
])}

The master taxonomy has 31 permitted tags. Both selected modeling notebooks omit the entirely unobserved `responses::other` output and predict 30 tags. Their primary macro scores therefore share the same denominator directly. No conversion from an earlier 31-tag score is substituted into the primary table. Agreement and RQ1 retain the full declared vocabulary, while support rules exclude unobserved regression predictors.

The modeling export preserves supplied text, labels, IDs and partitions. Light Unicode, HTML-entity and whitespace normalization preserves negation, punctuation, pronouns and word order. EDA uses a separate descriptive text view. Blank completed fields and explicit absence markers encode no named tag; unknown tags and conflicting duplicate annotations raise errors.

The workbook contains 508 historical review flags. The primary 11-column export retains those rows. Omission of review columns does not establish completed adjudication. No annotation is silently changed during export or output import.

## 4. Methods and recorded settings

Traditional classifiers use TF-IDF word unigrams and bigrams, at most 20,000 features, minimum document frequency 2, sublinear term frequency, float32 storage and no stop-word removal. Each fold learns its vectorizer on that fold's training rows. One-vs-rest fits one binary classifier per target. Five-fold multilabel stratification also uses TBe/PBu-group indicators. Seed 42 and fixed hyperparameters are used; no inner tuning loop is implemented.

{table(["Estimator", "Fixed settings"], [
    ["Logistic Regression", "C=1; balanced classes; max_iter=2000"],
    ["Linear SVM", "C=1; balanced classes; max_iter=5000"],
    ["Multinomial Naive Bayes", "alpha=1"],
    ["Random Forest", "200 trees; minimum leaf size 2; balanced_subsample"],
    ["SGD Logistic", "log_loss; alpha=0.0001; max_iter=2000"],
    ["XGBoost", "200 trees; depth 4; learning rate 0.05; subsample/column sample 0.8; hist"],
])}

The selected transformer run fine-tunes BERT, RoBERTa and DistilBERT for ten epochs per fit. It uses binary cross-entropy with logits, training-only positive weights clipped to 0.1-10, sigmoid threshold 0.5, maximum length 512, batch size 4, gradient accumulation 4, learning rate 0.00002, weight decay 0.01, 10% warmup and gradient clipping. The output names a Tesla T4 and reports bfloat16. All 18 fits and 180 epoch logs are present. All three tokenizers report zero development posts above 512 tokens; that is not a test-length audit.

Precision, recall and F1 use zero_division=0. Primary macro F1 averages 30 model targets; micro F1 pools positive-decision counts. Exact match requires every tag decision for a post to match. Hamming loss divides incorrect decisions by posts times model targets. Sample Jaccard assigns 1 to jointly empty sets. Fold SD describes variability and is not a confidence interval. Pooled OOF F1 need not equal mean fold F1. AP/AUC are not reconstructed because the selected notebook summaries do not include the required scores.

## 5. Primary completed-run comparison

{comparison}

All macro values in this table use the 30 target names recorded in both selected notebooks. Source summaries are printed to six decimals and are displayed here to four; no additional numeric precision is invented.

![Completed-run comparison](../reports/assets/verified_model_comparison.png)

Development error bars are sample SD across five folds. Test scores are final recorded comparisons. Exact transformer/traditional fold identity cannot be checked because their original fold-assignment CSVs were not supplied.

{metrics_table}

{inferences}

## 6. Agreement and RQ1 findings

Human agreement uses three 300-post worksheets aligned by explicit post IDs. The following ranges span the three pairwise comparisons. Mean tag kappa averages defined values and reports the denominator separately.

{agreement_table}

Jointly empty sets can raise all-post Jaccard, so active-only Jaccard is also exported. Kappa is undefined when its chance denominator is zero. Fleiss' kappa uses complete ratings across selected annotators. Perfect agreement on inherited TBe/PBu metadata is not independent reannotation evidence. Human/Qwen precision and recall are directional; kappa remains symmetric.

RQ1 uses 3,519 unique posts: Neither 1,122; TBe only 1,251; PBu only 472; Both 674. Tag prevalence divides positive posts by all posts in each group. The most frequent tag within each family is:

{profile_table}

Nominal regression uses Neither as reference, includes 29 sufficiently supported tags and controls for log word count. Tags require at least 30 positives overall and at least five positives and five negatives in every group. The unpenalized model converged. Representative adjusted estimates are:

{adjusted_table}

RRRs compare a specified group's relative probability versus Neither for tag presence versus absence conditional on included predictors. Social isolation and loneliness overlap conceptually with TBe, so strong associations can partly reflect construct similarity and shared text evidence. These corpus associations do not establish causal effects or clinical risk. Classifier scores are not RQ1 regression inputs; replacing model runs does not change the source workbook, group denominators or adjusted RRRs.

Every observed positive tag has a nonempty evidence field. The audit identifies 1,443 evidence strings that are not exact normalized substrings. Formatting and semantic adequacy require separate review; nonempty evidence alone establishes structural completeness.

## 7. Prompt type and output contracts

Both language-model programs use codebook-based zero-shot instructions: fixed rules and definitions without labeled demonstrations. Annotation requests exact evidence quotes; benchmarking requests direct tag arrays. These programs do not fine-tune weights or require a narrated reasoning trace.

{table(["Property", "Annotation program", "Benchmark program"], [
    ["Purpose", "Create reviewable annotations", "Evaluate predictions against existing references"],
    ["Default models", "qwen3.5:27b", "mistral:7b-instruct; gemma:2b; llama3.2:3b"],
    ["Prompt layout", "System codebook instructions and user post", "Instructions, definitions, schema and POST_JSON"],
    ["Output", "Tag keys with exact quote or null, needs_review, review_note", "Exactly four arrays of permitted tag strings"],
    ["Temperature / seed", "0 / 42", "0 / 42"],
    ["Context / output budget", "32,768 / 4,096 tokens", "8,192 / 768 tokens"],
    ["Attempts", "Five by default; zero selects unlimited retries", "At most three format attempts"],
    ["Post length", "Whole post subject to configured context", "Reject over 12,000 characters; character count is not token count"],
    ["Validation", "Required fields, tags, exact quote matching", "Required fields, valid tags, duplicate keys/tags, complete output"],
])}

The benchmark instruction prefix is copied below; all definitions, the schema and JSON-encoded post follow it in the implemented prompt.

```text
{prompt}
```

Exact templates and schemas are in `docs/prompts/`. Format validity does not establish semantic accuracy. Seeds and temperature settings do not guarantee identical outputs across runtimes. Excluding Qwen from the benchmark models does not remove possible reference-label bias. The local prompted-model benchmark has no newly completed generation results in this package.

## 8. Efficiency and recorded resource use

The selected traditional notebook performs 6 x (5 CV + 1 final) = 36 pipeline fits with 30 binary heads per fit. Sparse TF-IDF avoids dense document-by-vocabulary storage. CPU parallelism is capped at four workers. XGBoost handles one label head at a time while parallelizing internally. Its source output records `{t_run['xgboost_message']}`.

The transformer notebook performs 3 x 6 = 18 fits, ten epochs each. Batch size 4 with four accumulation steps gives a nominal effective batch size of 16 on one GPU. Dynamic padding reduces unnecessary padded tokens; a 512-token limit bounds sequence work. The self-attention component scales quadratically with sequence length. Tokenization occurs in the dataset loader rather than a persistent precomputed token cache.

{memory_table}

Memory values are the largest printed PyTorch allocated-memory peaks across each model's six fits, rounded to two decimals. They exclude allocator-reserved memory and other processes. The selected output reports 14.56 GiB total GPU VRAM. Device and precision descriptions reflect printed run telemetry.

Papermill metadata records these elapsed durations:

{timing_table}

The traditional whole-notebook time is {t_run['original_notebook_elapsed_seconds']/60:.2f} minutes. The transformer time is {r_run['original_notebook_elapsed_seconds']/3600:.2f} hours. Whole-notebook and stage times include setup, loading, report generation and other overhead. Runs use different execution configurations and workloads; these durations do not support an isolated per-model speedup claim.

Prompted benchmarking processes models sequentially and caches validated per-post responses under data/model/prompt/settings hashes. Sequential loading bounds concurrent model memory, and cache reuse avoids repeated requests. Request throughput distinguishes fresh requests from cached posts and includes retries; cache hits are not generation-speed measurements. No unmeasured energy or monetary cost is claimed.

Local result verification and analysis timings are separate from source model-training timings:

{local_timings}

The current display/audit process records {record['elapsed_seconds']:.2f} seconds and a process peak RSS of {record['process_peak_rss_mib']:.1f} MiB. This covers historical prediction checks and primary output import/display; it is not model fitting or GPU memory. Historical timing 806.54 seconds belongs to an earlier 31-tag baseline experiment and is excluded from the primary timing comparison.

## 9. Execution, evidence and deliverables

```bash
python -m pip install -r requirements.txt
python scripts/show_results.py
python python/05_traditional_text_classification.py
python python/06_transformer_text_classification.py
```

The model Python counterparts display recorded scores and inferences by default. Add `--train` for fresh fitting after installing the corresponding model dependencies and weights. Original source notebooks are archived byte-for-byte. Repository versions adapt only documented paths/helper setup and narrative; original completed output and execution counts remain visible.

The primary evidence is the two latest selected completed notebooks. Their 30-label names and positive supports match the project in every printed test/OOF report. Original predictions, data hashes and fold files were absent; those artifacts are not fabricated. The earlier 31-tag experiment remains in `results/traditional/` and is separately verified from twelve prediction tables. Its scores are not substituted for the new traditional run. The earlier three-epoch transformer notebook remains historical under `results/archive/`.

Notebooks 00, 01, 02, 03 and 07 retain local completed output. Notebooks 05 and 06 retain the selected completed modeling output. Notebook 07 explicitly documents the 31-tag RQ1 versus 30-target modeling distinction and verifies its unchanged source counts. Phrase analysis requires the English spaCy model; demographic experiments require a separate absent manual age/gender CSV.

{table(["Deliverable", "Content"], [
    ["python/", "Ten documented Python notebook counterparts"],
    ["notebooks/05_*, 06_*, 07_*", "Selected model runs and updated RQ1 interpretation"],
    ["results/traditional_completed/", "Selected six-baseline summaries, printed reports and provenance"],
    ["results/transformers/", "Selected ten-epoch transformer summaries, telemetry and provenance"],
    ["results/verification/", "Primary comparison and separate historical prediction audit"],
    ["docs/prompts/", "Exact prompt prefixes and schemas"],
    ["reports/MindMiner_Documented_Code.pdf", "Complete matching Python source and this report"],
    ["reports/source_manifest.json", "SHA256 of every printed Python file"],
])}

## 10. Project evidence

All primary values originate from the selected source notebooks and their archived outputs. `results/traditional_completed/import_provenance.json` and `results/transformers/import_provenance.json` retain source hashes, counts, settings, printed precision, telemetry and missing-artifact limits. Agreement and RQ1 values originate from their executed workbook analyses. The historical prediction audit uses `metrics_verification.csv` and `verified_model_comparison.csv`. The source workbook and codebook are preserved. No source-post text or evidence quote is reproduced in this report.
'''
