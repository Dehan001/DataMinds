"""Import completed transformer notebook outputs without executing training.

Usage: python scripts/import_transformer_results.py PATH_TO_EXECUTED_NOTEBOOK
Original notebook bytes, summary values, printed per-label reports, memory
telemetry and provenance are retained. Invalid or incomplete output raises
an error. Prediction-level verification requires the original prediction CSVs.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindminer_transformer_results import import_executed_notebook, show_transformer_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    provenance = import_executed_notebook(args.notebook)
    print(f"Imported {provenance['completed_fits_observed']} completed fits and {provenance['epoch_logs_observed']} epoch logs.")
    show_transformer_results()


if __name__ == "__main__":
    main()
