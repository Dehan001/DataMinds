"""Display selected completed runs, audit historical predictions, and document inferences.

Usage: python scripts/show_results.py
No model fitting or external service is required. The selected two 30-target run summaries are imported from printed output.
Historical 31-target OOF/test metrics are separately recomputed after ID and
reference-label checks. Development-fold means/std are also recomputed using
the saved fold plan. Failed verification raises an error before conclusions
are written. No new training is performed. Primary imported scores are distinguished from the historical audit.
"""
from pathlib import Path
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
try:
    import resource
except ImportError:  # Windows does not provide the Unix resource module.
    resource = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindminer_codebook import FIELDS, LABELS
from mindminer_utils import load_data, encode_labels, metrics, save_json, file_hash
from mindminer_transformer_results import combined_comparison, transformer_inferences


def align_predictions(path, expected):
    """Align one complete prediction table to dataset IDs and verify its truth."""
    saved = pd.read_csv(path, dtype={"post_id": str}, keep_default_na=False)
    if saved.post_id.duplicated().any() or set(saved.post_id) != set(expected.post_id):
        raise ValueError(f"Incomplete or duplicated prediction IDs: {path}")
    saved = saved.set_index("post_id").loc[expected.post_id].reset_index()
    reference = encode_labels(saved.rename(columns={"true_" + f: f for f in FIELDS}))
    prediction = encode_labels(saved.rename(columns={"pred_" + f: f for f in FIELDS}))
    if not np.array_equal(reference, encode_labels(expected)):
        raise ValueError(f"Saved reference labels differ from the current dataset: {path}")
    return reference, prediction


def run():
    """Return display tables, supported inferences, and verification provenance."""
    started = time.perf_counter()
    source = ROOT / "data/processed/final_dataset.csv"
    posts, dev, test, audit = load_data(source)
    saved_cv = pd.read_csv(ROOT / "results/traditional/cv_comparison_mean_std.csv").set_index("model")
    saved_test = pd.read_csv(ROOT / "results/traditional/test_comparison.csv").set_index("model")
    plan = pd.read_csv(ROOT / "results/traditional/cv_fold_assignments.csv", dtype={"post_id": str})
    if plan.post_id.duplicated().any() or set(plan.post_id) != set(dev.post_id):
        raise ValueError("Development fold plan does not cover the current development set.")
    plan = plan.set_index("post_id").loc[dev.post_id]
    rows, checks, sources = [], [], []
    for model in saved_cv.index:
        folder = ROOT / "results/traditional" / model
        xt, pt = align_predictions(folder / "test/predictions.csv", test)
        xd, pdv = align_predictions(folder / "development_oof/predictions.csv", dev)
        measured = metrics(xt, pt)
        oof = metrics(xd, pdv)
        stored_oof = pd.read_csv(folder / "development_oof/overall_metrics.csv").iloc[0]
        for partition, observed, stored in [("test", measured, saved_test.loc[model]), ("development_oof", oof, stored_oof)]:
            for name, value in observed.items():
                if name not in stored or not np.isclose(value, stored[name], atol=1e-10, rtol=1e-9):
                    raise ValueError(f"Metric mismatch: {model} / {partition} / {name}")
            checks.append({"model": model, "partition": partition, "n_posts": len(xt) if partition == "test" else len(xd),
                           "metrics_verified": len(observed), "reference_labels_verified": True, "passed": True})
        fold_scores = [metrics(xd[plan.cv_fold.eq(k)], pdv[plan.cv_fold.eq(k)])["f1_macro"] for k in range(1, 6)]
        mean, std = np.mean(fold_scores), np.std(fold_scores, ddof=1)
        if not np.isclose(mean, saved_cv.loc[model, "f1_macro_mean"]) or not np.isclose(std, saved_cv.loc[model, "f1_macro_std"]):
            raise ValueError(f"Fold summary mismatch for {model}")
        rows.append({"model": model, "cv_macro_f1_mean": mean, "cv_macro_f1_sd": std,
                     "test_macro_f1_31": measured["f1_macro"], "test_micro_f1": measured["f1_micro"],
                     "test_precision_micro": measured["precision_micro"], "test_recall_micro": measured["recall_micro"],
                     "test_exact_match": measured["exact_match_accuracy"]})
        for partition in ["test", "development_oof"]:
            file = folder / partition / "predictions.csv"
            sources.append({"path": str(file.relative_to(ROOT)), "sha256": file_hash(file)})
    table = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)
    selected = table.iloc[0]
    micro_best = table.loc[table.test_micro_f1.idxmax()]
    labels = pd.read_csv(ROOT / "results/traditional/LogisticRegression/test/per_label_metrics.csv")
    absent = labels.loc[labels.support.eq(0), "label"].tolist()
    low = labels.loc[labels.support.gt(0)].sort_values("f1").iloc[0]
    high = labels.loc[labels.support.gt(0)].sort_values("f1", ascending=False).iloc[0]
    combined = combined_comparison()
    roberta = combined.loc[combined.model.eq("RoBERTa")].iloc[0]
    logistic = combined.loc[combined.model.eq("LogisticRegression")].iloc[0]
    t_prov = json.loads((ROOT / "results/traditional_completed/import_provenance.json").read_text())
    r_prov = json.loads((ROOT / "results/transformers/import_provenance.json").read_text())
    ro_labels = pd.read_csv(ROOT / "results/transformers/RoBERTa/test/per_label_metrics_printed.csv")
    weakest = ro_labels.sort_values("f1").iloc[0]
    statements = [
        f"The selected traditional notebook chooses LogisticRegression by development macro F1: {logistic.cv_macro_f1_30:.4f} +/- {logistic.cv_macro_f1_sd_30:.4f} over 30 targets. Its test macro F1 is {logistic.test_macro_f1_30:.4f} and micro F1 is {logistic.test_micro_f1:.4f}.",
        f"The selected ten-epoch transformer run chooses RoBERTa by development macro F1: {roberta.cv_macro_f1_30:.4f} +/- {roberta.cv_macro_f1_sd_30:.4f}. Its test macro F1 is {roberta.test_macro_f1_30:.4f} and micro F1 is {roberta.test_micro_f1:.4f}.",
        "The primary nine-model comparison uses the 30 target names recorded in both newly supplied notebooks. No denominator conversion or historical score substitution is used.",
        "RoBERTa has the highest recorded test macro and micro F1 among these nine models. The combined ranking is descriptive; each source notebook selected its candidate using its own development scores.",
        "SGDLogistic has a slightly higher test macro F1 than LogisticRegression in the selected baseline notebook, while LogisticRegression has higher development macro F1. Test inspection does not replace the stated development selection rule.",
        f"RoBERTa exact-match accuracy is {100 * roberta.test_exact_match:.2f}%; high tag-level F1 does not imply that complete post-level sets are usually recovered.",
        f"RoBERTa's weakest printed tag is {weakest.label}, with F1={weakest.f1:.4f} on {int(weakest.support)} positive test posts. Aggregate performance masks rare-label weaknesses.",
        "The master codebook contains 31 tags; both selected modeling runs omit the entirely unobserved responses::other target. Agreement and RQ1 retain the declared 31-tag taxonomy, while the primary model comparison has 30 outputs.",
        f"Papermill records {t_prov['original_notebook_elapsed_seconds']/60:.2f} minutes for the selected traditional notebook and {r_prov['original_notebook_elapsed_seconds']/60:.2f} minutes for the transformer notebook. These are whole-notebook times on different execution configurations, including setup and reporting overhead.",
        "Partition sizes and all printed tag supports match the current project for both supplied runs. Their row predictions, source-data hashes and original folds are absent. The twelve historical prediction tables are separately recomputed and are not presented as the predictions behind the newly supplied scores.",
        "All scores measure agreement with the supplied references. The workbook retains historical review flags; these scores do not establish independent human adjudication, clinical validity or causal effects.",
        "The supplied notebooks contain completed output and their original execution counts. Training is not repeated during display. Prompted-model benchmarking and demographic analyses retain their separately documented availability limits.",
    ]
    output = ROOT / "results/verification"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(output / "metrics_verification.csv", index=False)
    table.to_csv(output / "verified_model_comparison.csv", index=False)
    (output / "inferences.txt").write_text("\n\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1)) + "\n")
    (output / "transformer_inferences.txt").write_text("\n\n".join(transformer_inferences()) + "\n")
    record = {"operation": "recompute retained prediction metrics; no fitting", "python": platform.python_version(),
              "platform": platform.platform(), "elapsed_seconds": time.perf_counter() - started,
              "process_peak_rss_mib": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != "darwin" else 1024**2)) if resource else None,
              "dataset_sha256": audit["source_sha256"], "n_posts": len(posts), "development_posts": len(dev),
              "test_posts": len(test), "declared_tags": len(LABELS), "selected_model": selected.model,
              "reference_label_checks": "passed for all twelve prediction tables", "sources": sources}
    record.update({"selected_traditional_model": "LogisticRegression",
                   "primary_result_evidence": "Two latest supplied 30-target completed notebooks; original prediction CSVs absent",
                   "historical_prediction_checks": "Twelve tables from the separate earlier 31-target experiment",
                   "selected_transformer_in_supplied_run": "RoBERTa",
                   "descriptive_comparison_targets": 30,
                   "transformer_evidence": "Latest ten-epoch completed notebook output; no prediction-level recomputation",
                   "transformer_source_notebook_sha256": json.loads((ROOT / "results/transformers/import_provenance.json").read_text())["source_notebook_sha256"]})
    save_json(output / "execution_record.json", record)
    return combined, statements, record


def main():
    """Print actual scores and their interpretation on ordinary execution."""
    table, statements, record = run()
    print("\nLATEST COMPLETED TRADITIONAL AND TRANSFORMER RUNS: 30 TARGETS\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nINFERENCES\n")
    for i, statement in enumerate(statements, 1):
        print(f"{i}. {statement}\n")
    memory = f"{record['process_peak_rss_mib']:.1f} MiB" if record['process_peak_rss_mib'] is not None else "unavailable on this platform"
    print(f"Historical prediction verification: passed | Both primary run outputs: imported | Elapsed: {record['elapsed_seconds']:.2f} s | Process peak RSS: {memory}")
    print("Timing measures this audit only; it is not model-training or generation latency.")


if __name__ == "__main__":
    main()
