"""Import recorded transformer outputs and align aggregate comparisons.

The supplied notebook contains completed GPU output, including visible
dataframe summaries; their printed six-decimal precision is preserved. Import reads those
outputs without executing notebook code. Row predictions, fold assignments,
original run-settings files and training times are not contained in the
notebook, so they are not represented as independently verified artifacts.
"""
from pathlib import Path
from html.parser import HTMLParser
import ast
import base64
import hashlib
import json
import re
import shutil
import numpy as np
import pandas as pd
from mindminer_codebook import LABELS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("BERT", "RoBERTa", "DistilBERT")
TRADITIONAL_MODELS = ("LogisticRegression", "LinearSVM", "MultinomialNB", "RandomForest", "SGDLogistic", "XGBoost")
RUN_LABELS = [label for label in LABELS if label != "responses::other"]


class _DataframeTable(HTMLParser):
    """Read the static HTML table; scripts and widgets are ignored."""
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], [], []
        self.in_table = self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.in_table = True
        elif self.in_table and tag == "tr":
            self.row = []
        elif self.in_table and tag in {"th", "td"}:
            self.in_cell, self.cell = True, []

    def handle_data(self, text):
        if self.in_cell:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if self.in_table and tag in {"td", "th"} and self.in_cell:
            self.row.append("".join(self.cell).strip())
            self.in_cell = False
        elif self.in_table and tag == "tr":
            self.rows.append(self.row)
        elif tag == "table":
            self.in_table = False


def _text(output):
    value = output.get("text", output.get("data", {}).get("text/plain", ""))
    return "".join(value) if isinstance(value, list) else value


def _summary_table(output, expected_models=MODELS):
    """Read six-decimal HTML values, optionally resolving embedded exact values.

    Embedded samples need not preserve row order. Each value is matched to
    the displayed six-decimal value. Ambiguous or missing matches raise an
    error rather than assign a value by an assumed sample order.
    """
    data = output["data"]
    parser = _DataframeTable()
    raw_html = data["text/html"]
    parser.feed("".join(raw_html) if isinstance(raw_html, list) else raw_html)
    headers = parser.rows[0]
    displayed = [row for row in parser.rows if row and row[0] in expected_models]
    intrinsic = data.get("application/vnd.google.colaboratory.intrinsic+json")
    properties = ({f["column"]: f["properties"] for f in json.loads(intrinsic["summary"])["fields"]}
                  if intrinsic else None)
    rows = []
    for row in displayed:
        record = {"model": row[0]}
        for column, visible in zip(headers[1:], row[1:]):
            if properties is None:
                record[column] = float(visible)
                continue
            samples = properties[column]["samples"]
            matches = {float(v) for v in samples if np.isclose(float(v), float(visible), atol=0.50001e-6, rtol=0)}
            if len(matches) != 1:
                raise ValueError(f"Unresolved full-precision value: {row[0]} / {column}")
            record[column] = matches.pop()
        rows.append(record)
    result = pd.DataFrame(rows)
    if len(result) != len(expected_models) or set(result.model) != set(expected_models):
        raise ValueError("Summary table does not cover the expected model list.")
    return result


def import_executed_notebook(source):
    """Extract completed outputs, original source, summaries and provenance."""
    source = Path(source).resolve()
    notebook = json.loads(source.read_text())
    folder = ROOT / "results/transformers"
    source_dir = folder / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    archived = source_dir / "02_transformer_models_executed.ipynb"
    if archived.resolve() != source:
        shutil.copyfile(source, archived)
    cv_output = test_output = None
    sources, settings, logs = [], {}, []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        sources.append({"cell_index": index, "source": code})
        if "EPOCHS =" in code:
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in {
                            "MODEL_NAMES", "SEED", "N_SPLITS", "MAX_LENGTH", "BATCH_SIZE",
                            "GRAD_ACCUMULATION", "EPOCHS", "LEARNING_RATE", "WEIGHT_DECAY", "USE_CLASS_WEIGHTS"
                        }:
                            settings[target.id] = ast.literal_eval(node.value)
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                raise ValueError("The supplied run contains an error output.")
            logs.append(_text(output))
            data = output.get("data", {})
            if "text/html" in data and any(key in _text(output) for key in ["f1_macro_mean", "f1_macro"]):
                frame = _summary_table(output)
                if "f1_macro_mean" in frame:
                    cv_output = frame
                elif "f1_macro" in frame:
                    test_output = frame
    if cv_output is None or test_output is None:
        raise ValueError("Completed development and test summary tables are required.")
    log = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(logs))
    counts = re.search(r"Posts: (\d+) \| development \(train \+ val\): (\d+) \| untouched test: (\d+)", log)
    targets = re.search(r"Targets: (\d+)", log)
    if not counts or not targets or int(targets.group(1)) != 30:
        raise ValueError("Expected recorded dataset counts and 30 targets.")
    counts = [int(v) for v in counts.groups()]
    model_reports = {}
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            text = _text(output)
            for match in re.finditer(r"Classification report [^\n]*results/transformers/(BERT|RoBERTa|DistilBERT)/(test|development_oof)\s*\n", text):
                model, partition = match.groups()
                report = text[match.end():].strip()
                rows = []
                for line in report.splitlines():
                    row = re.match(r"^\s*((?:stressors|relationships|emotions|responses)::.+?)\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d+)\s*$", line)
                    if row:
                        label, precision, recall, f1, support = row.groups()
                        rows.append({"label": label, "precision": float(precision), "recall": float(recall),
                                     "f1": float(f1), "support": int(support)})
                if [r["label"] for r in rows] != RUN_LABELS:
                    raise ValueError(f"Printed target vocabulary differs: {model} / {partition}")
                model_reports[(model, partition)] = rows
                destination = folder / model / partition
                destination.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(destination / "per_label_metrics_printed.csv", index=False)
                (destination / "classification_report_printed.txt").write_text(report + "\n")
    if set(model_reports) != {(m, p) for m in MODELS for p in ["test", "development_oof"]}:
        raise ValueError("Expected OOF and test reports for each transformer.")

    # Compare support totals with the verified current data. Matching aggregate
    # counts does not prove row identity or the original fold assignments.
    checks = []
    for (model, partition), rows in model_reports.items():
        current = pd.read_csv(ROOT / f"results/traditional/LogisticRegression/{partition}/per_label_metrics.csv").set_index("label")
        printed = pd.DataFrame(rows).set_index("label")
        if not np.array_equal(printed.support, current.loc[printed.index, "support"]):
            raise ValueError(f"Label support differs from project data: {model} / {partition}")
        checks.append({"model": model, "partition": partition, "declared_labels": len(printed),
                       "label_names_match": True, "positive_support_matches": True,
                       "row_predictions_available": False})
    pd.DataFrame(checks).to_csv(folder / "support_validation.csv", index=False)
    cv_output.to_csv(folder / "cv_comparison_mean_std.csv", index=False)
    test_output.to_csv(folder / "test_comparison.csv", index=False)
    for model in MODELS:
        sub = test_output[test_output.model == model].copy()
        sub.insert(1, "n_posts", counts[2])
        sub.to_csv(folder / model / "test/overall_metrics_imported.csv", index=False)
    selected = cv_output.sort_values("f1_macro_mean", ascending=False).iloc[0].model
    (folder / "selected_by_cv.json").write_text(json.dumps({"model": selected, "metric": "mean development macro F1 over 30 run targets", "source": "supplied completed notebook"}, indent=2))

    # Capture observed per-fit epoch counts and rounded memory telemetry.
    efficiency = []
    for cell in notebook["cells"]:
        text = "\n".join(_text(o) for o in cell.get("outputs", []))
        pattern = r"(?:\n|^)(BERT|RoBERTa|DistilBERT) \| fold (\d)/5|(?:\n|^)Final development fit: (BERT|RoBERTa|DistilBERT)"
        markers = list(re.finditer(pattern, text))
        for k, marker in enumerate(markers):
            model = marker.group(1) or marker.group(3)
            fit = "fold_" + marker.group(2) if marker.group(2) else "final_development"
            segment = text[marker.end():markers[k+1].start() if k+1 < len(markers) else len(text)]
            epochs = re.findall(r"Epoch (\d+)/(\d+) \| training loss ([0-9.]+)", segment)
            peaks = [float(v) for v in re.findall(r"PyTorch VRAM allocated: [0-9.]+ GiB; peak: ([0-9.]+) GiB", segment)]
            if len(epochs) != settings["EPOCHS"] or [int(e[0]) for e in epochs] != list(range(1, settings["EPOCHS"] + 1)):
                raise ValueError(f"Incomplete epoch log: {model} / {fit}")
            efficiency.append({"model": model, "fit": fit, "epochs_observed": len(epochs),
                               "last_epoch_training_loss": float(epochs[-1][2]),
                               "peak_cuda_allocated_gib_printed": max(peaks) if peaks else None,
                               "training_elapsed_seconds": None})
    if len(efficiency) != 18:
        raise ValueError(f"Expected 18 completed fits, found {len(efficiency)}")
    pd.DataFrame(efficiency).to_csv(folder / "training_efficiency_printed.csv", index=False)
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            encoded = output.get("data", {}).get("image/png")
            if encoded:
                (folder / "cv_macro_f1.png").write_bytes(base64.b64decode("".join(encoded) if isinstance(encoded, list) else encoded))
    (source_dir / "execution_output.txt").write_text(log)
    provenance = {"status": "completed supplied run", "source": str(archived.relative_to(ROOT)),
                  "source_notebook_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "source_execution_counts": [c.get("execution_count") for c in notebook["cells"] if c["cell_type"] == "code"], "completed_fits_observed": len(efficiency),
                  "epoch_logs_observed": sum(r["epochs_observed"] for r in efficiency),
                  "n_posts": counts[0], "development_posts": counts[1], "test_posts": counts[2],
                  "target_labels": RUN_LABELS, "target_count": 30, "omitted_codebook_tag": "responses::other",
                  "settings": settings, "python_version_in_metadata": notebook.get("metadata", {}).get("language_info", {}).get("version"),
                  "gpu": re.search(r"GPU: ([^\n]+)", log).group(1),
                  "total_gpu_vram_gib_printed": float(re.search(r"Total VRAM \(GiB\): ([0-9.]+)", log).group(1)),
                  "mixed_precision": re.search(r"Mixed precision: ([^\n]+)", log).group(1),
                  "summary_precision": "Six-decimal values printed in the supplied HTML tables; no extra precision inferred" if not any("application/vnd.google.colaboratory.intrinsic+json" in o.get("data", {}) for c in notebook["cells"] for o in c.get("outputs", [])) else "Full-precision embedded metadata matched to visible cells",
                  "per_label_precision": "Printed four-decimal values; no fabricated additional precision",
                  "data_evidence": "Reported partition sizes and all 30 tag supports match the project; original source hash and row IDs unavailable",
                  "row_predictions_available": False, "original_fold_plan_available": False,
                  "original_notebook_elapsed_seconds": notebook.get("metadata", {}).get("papermill", {}).get("duration"),
                  "original_cell_elapsed_seconds": {str(i): c.get("metadata", {}).get("papermill", {}).get("duration") for i, c in enumerate(notebook["cells"]) if c["cell_type"] == "code"},
                  "original_per_fit_training_times_available": False, "locally_retrained": False,
                  "selected_transformer": selected}
    (folder / "import_provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance


def import_traditional_notebook(source):
    """Import the latest completed six-baseline run, preserving printed precision."""
    source = Path(source).resolve()
    notebook = json.loads(source.read_text())
    folder = ROOT / "results/traditional_completed"
    source_dir = folder / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    archived = source_dir / "05_traditional_models_executed.ipynb"
    shutil.copyfile(source, archived)
    cv = test = None
    logs, reports, settings = [], {}, {}
    for cell in notebook["cells"]:
        code = "".join(cell.get("source", []))
        if cell["cell_type"] == "code" and "MAX_FEATURES =" in code:
            for node in ast.parse(code).body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in {"SEED", "N_SPLITS", "MAX_FEATURES"}:
                            settings[target.id] = ast.literal_eval(node.value)
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                raise ValueError("Traditional notebook includes an error output.")
            text = _text(output)
            logs.append(text)
            data = output.get("data", {})
            if "text/html" in data and "f1_macro" in text:
                frame = _summary_table(output, TRADITIONAL_MODELS)
                if "f1_macro_mean" in frame:
                    cv = frame
                elif "f1_macro" in frame:
                    test = frame
            for match in re.finditer(r"Classification report [^\n]*results/traditional/([A-Za-z]+)/((?:test|development_oof))\s*\n", text):
                model, partition = match.groups()
                report = text[match.end():]
                report = re.split(r"\nClassification report [^\n]*results/traditional/", report, maxsplit=1)[0].strip()
                rows = []
                for line in report.splitlines():
                    row = re.match(r"^\s*((?:stressors|relationships|emotions|responses)::.+?)\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d\.\d{4})\s+(\d+)\s*$", line)
                    if row:
                        label, precision, recall, f1, support = row.groups()
                        rows.append({"label": label, "precision": float(precision), "recall": float(recall), "f1": float(f1), "support": int(support)})
                if [r["label"] for r in rows] != RUN_LABELS:
                    raise ValueError(f"Unexpected traditional target order: {model} / {partition}")
                reports[(model, partition)] = rows
                destination = folder / model / partition
                destination.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(destination / "per_label_metrics_printed.csv", index=False)
                (destination / "classification_report_printed.txt").write_text(report + "\n")
            if "image/png" in data:
                encoded = data["image/png"]
                (folder / "cv_macro_f1.png").write_bytes(base64.b64decode("".join(encoded) if isinstance(encoded, list) else encoded))
    if cv is None or test is None or len(reports) != 12:
        raise ValueError("The completed six-model notebook requires summaries and all twelve label reports.")
    checks = []
    for (model, partition), rows in reports.items():
        historical = pd.read_csv(ROOT / f"results/traditional/LogisticRegression/{partition}/per_label_metrics.csv").set_index("label")
        current = pd.DataFrame(rows).set_index("label")
        if not np.array_equal(current.support, historical.loc[current.index, "support"]):
            raise ValueError(f"Traditional label support differs: {model} / {partition}")
        checks.append({"model": model, "partition": partition, "label_names_match": True,
                       "positive_support_matches": True, "row_predictions_available": False})
    pd.DataFrame(checks).to_csv(folder / "support_validation.csv", index=False)
    cv.to_csv(folder / "cv_comparison_mean_std.csv", index=False)
    test.to_csv(folder / "test_comparison.csv", index=False)
    log = "\n".join(logs)
    (source_dir / "execution_output.txt").write_text(log)
    if not re.search(r"Targets: 30", log):
        raise ValueError("The supplied traditional experiment must report 30 targets.")
    observed_folds = re.findall(r"(?:LogisticRegression|LinearSVM|MultinomialNB|RandomForest|SGDLogistic|XGBoost) \| fold (\d)/5", log)
    if len(observed_folds) != 30:
        raise ValueError("Expected 30 completed traditional CV fold logs.")
    provenance = {"status": "completed supplied run", "source": str(archived.relative_to(ROOT)),
                  "source_notebook_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "source_execution_counts": [c.get("execution_count") for c in notebook["cells"] if c["cell_type"] == "code"],
                  "models": list(TRADITIONAL_MODELS), "target_labels": RUN_LABELS, "target_count": 30,
                  "settings": settings, "n_posts": 3519, "development_posts": 2462, "test_posts": 1057,
                  "completed_cv_fits_observed": len(observed_folds), "completed_final_reports_observed": 6,
                  "summary_precision": "Six-decimal values printed in the supplied HTML tables",
                  "per_label_precision": "Four-decimal printed values with integer support",
                  "python_version_in_metadata": notebook.get("metadata", {}).get("language_info", {}).get("version"),
                  "device_message": re.search(r"scikit-learn uses CPU;[^\n]+", log).group(0),
                  "xgboost_message": re.search(r"XGBoost [^\n]*device: [^\n]+", log).group(0),
                  "original_notebook_elapsed_seconds": notebook.get("metadata", {}).get("papermill", {}).get("duration"),
                  "original_cell_elapsed_seconds": {str(i): c.get("metadata", {}).get("papermill", {}).get("duration") for i, c in enumerate(notebook["cells"]) if c["cell_type"] == "code"},
                  "data_evidence": "All tag supports match project data; original row IDs, dataset hash and folds absent",
                  "row_predictions_available": False, "original_fold_plan_available": False,
                  "locally_retrained": False, "selected_traditional": cv.sort_values("f1_macro_mean", ascending=False).iloc[0].model}
    (folder / "import_provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance


def combined_comparison():
    """Compare the latest two completed runs directly on their 30 targets.

    Traditional and transformer values are imported from the selected source
    notebooks. No denominator rescaling is used in the primary comparison.
    The historical 31-tag predictions remain a separately audited experiment.
    """
    rows = []
    for directory, family, models in [("traditional_completed", "Traditional", TRADITIONAL_MODELS), ("transformers", "Transformer", MODELS)]:
      cv = pd.read_csv(ROOT / f"results/{directory}/cv_comparison_mean_std.csv").set_index("model")
      test = pd.read_csv(ROOT / f"results/{directory}/test_comparison.csv").set_index("model")
      for model in models:
        rows.append({"model": model, "family": family, "trained_targets": 30,
                     "cv_macro_f1_30": cv.loc[model, "f1_macro_mean"],
                     "cv_macro_f1_sd_30": cv.loc[model, "f1_macro_std"],
                     "test_macro_f1_30": test.loc[model, "f1_macro"],
                     "test_micro_f1": test.loc[model, "f1_micro"],
                     "test_exact_match": test.loc[model, "exact_match_accuracy"],
                     "evidence": "Latest completed notebook output; predictions absent"})
    frame = pd.DataFrame(rows).sort_values("cv_macro_f1_30", ascending=False).reset_index(drop=True)
    frame.to_csv(ROOT / "results/verification/combined_model_comparison_30.csv", index=False)
    return frame


def transformer_inferences():
    """Interpret the supplied run without claiming a local training rerun."""
    folder = ROOT / "results/transformers"
    cv = pd.read_csv(folder / "cv_comparison_mean_std.csv").set_index("model")
    test = pd.read_csv(folder / "test_comparison.csv").set_index("model")
    labels = pd.read_csv(folder / "RoBERTa/test/per_label_metrics_printed.csv")
    low = labels.sort_values("f1").iloc[0]
    return [
        f"RoBERTa leads the three-transformer development comparison: macro F1 {cv.loc['RoBERTa', 'f1_macro_mean']:.4f} +/- {cv.loc['RoBERTa', 'f1_macro_std']:.4f}. Its test macro F1 is {test.loc['RoBERTa', 'f1_macro']:.4f} and micro F1 is {test.loc['RoBERTa', 'f1_micro']:.4f}, over the recorded 30 targets.",
        "The selected supplied run completes 15 development-fold fits and three final development fits, each for ten epochs (180 epoch logs). The three-epoch source is retained only as a separate historical run.",
        "Both latest selected notebooks use the same 30 target names. Their primary comparison uses the printed 30-target scores directly. Historical 31-target scores are separately labeled and are not substituted for this traditional run.",
        f"RoBERTa exact-match accuracy is {100 * test.loc['RoBERTa', 'exact_match_accuracy']:.2f}%. Strong aggregate F1 still coexists with frequent complete-set errors.",
        f"RoBERTa's weakest printed tag is {low.label} (F1={low.f1:.4f}, support={int(low.support)}). Rare-tag support and per-tag errors remain important even for the strongest model.",
        "The run output names a Tesla T4 and reports bfloat16. Printed PyTorch peak allocated memory is retained. Papermill records total notebook and stage durations, which include loading and reporting overhead and do not provide isolated per-model training times.",
        "The primary summaries retain their six-decimal printed precision and per-label reports retain four decimals. Reported partition counts and all 30 tag supports match the project. Original prediction CSVs, source-data hashes and fold assignments were not supplied, so these are imported results rather than prediction-level recomputation.",
    ]



def show_transformer_results():
    """Display scores and supported inferences without GPU dependencies."""
    folder = ROOT / "results/transformers"
    cv = pd.read_csv(folder / "cv_comparison_mean_std.csv")
    test = pd.read_csv(folder / "test_comparison.csv")
    frame = cv.merge(test, on="model").sort_values("f1_macro_mean", ascending=False)
    print("\nCOMPLETED TRANSFORMER RUN: 30 TARGETS, TEN EPOCHS\n")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nRESULTS AND INFERENCES\n")
    for i, statement in enumerate(transformer_inferences(), 1):
        print(f"{i}. {statement}\n")


def show_traditional_results():
    """Display the selected completed baseline run without fitting models."""
    folder = ROOT / "results/traditional_completed"
    frame = pd.read_csv(folder / "cv_comparison_mean_std.csv").merge(
        pd.read_csv(folder / "test_comparison.csv"), on="model"
    ).sort_values("f1_macro_mean", ascending=False)
    print("\nSELECTED COMPLETED TRADITIONAL RUN: 30 TARGETS\n")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nLogistic Regression is selected by development macro F1. Test scores are reported after that choice.")
    print("Original notebook output and counts are preserved. Printed summaries have six-decimal precision; source predictions and folds were not supplied.")
    print("The combined transformer/baseline comparison is available with python scripts/show_results.py.")
