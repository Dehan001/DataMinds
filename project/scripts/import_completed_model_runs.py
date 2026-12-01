"""Import the selected completed traditional and transformer notebooks.

Usage: python scripts/import_completed_model_runs.py --traditional PATH --transformer PATH
Reads recorded output without executing notebook code or performing training.
Original source bytes, printed precision, support checks and timing metadata
are retained. The primary comparison uses both notebooks' 30 targets directly.
"""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindminer_transformer_results import import_traditional_notebook, import_executed_notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traditional", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, required=True)
    args = parser.parse_args()
    baseline = import_traditional_notebook(args.traditional)
    transformer = import_executed_notebook(args.transformer)
    print("Imported baseline CV fits:", baseline["completed_cv_fits_observed"])
    print("Imported transformer fits:", transformer["completed_fits_observed"])
    print("Recorded transformer epoch logs:", transformer["epoch_logs_observed"])
    print("Run python scripts/show_results.py to refresh the primary comparison and historical audit.")


if __name__ == "__main__":
    main()
