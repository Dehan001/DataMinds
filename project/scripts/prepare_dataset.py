"""Export the supplied reference worksheet into the modeling schema.

Usage: python scripts/prepare_dataset.py
The workbook remains the source of truth. This export preserves its 3,522
rows and their annotations; shared loading subsequently removes duplicate
texts. Historical review flags are counted in the audit and are not treated
as proof of completed adjudication. The primary export retains those rows
to reproduce the supplied experiment; no annotation is silently changed.
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindminer_utils import DATA_COLUMNS, file_hash, save_json


def main():
    """Write a column-preserving CSV and its source/annotation provenance."""
    source = ROOT / "data/processed&annotations/final_dataset.xlsx"
    destination = ROOT / "data/processed/final_dataset.csv"
    data = pd.read_excel(source, sheet_name="ground_truth")
    missing = set(DATA_COLUMNS) - set(data)
    if missing:
        raise ValueError(f"Missing modeling columns: {sorted(missing)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    data[DATA_COLUMNS].to_csv(destination, index=False)
    audit = {"workbook": str(source.relative_to(ROOT)), "worksheet": "ground_truth",
             "workbook_sha256": file_hash(source), "modeling_csv_sha256": file_hash(destination),
             "source_rows": len(data), "columns": DATA_COLUMNS,
             "historically_review_flagged_rows_retained": int(data.label_needs_review.fillna(False).astype(bool).sum()),
             "label_changes": 0, "review_filter_applied": False}
    save_json(ROOT / "results/verification/dataset_export.json", audit)
    print(f"Exported {len(data):,} rows to {destination.relative_to(ROOT)}")
    print("Reference labels and split membership preserved; historical review flags recorded.")


if __name__ == "__main__":
    main()
