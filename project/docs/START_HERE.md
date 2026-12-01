# Run the project

1. Install `requirements.txt` in an isolated Python environment.
2. Run `python scripts/show_results.py` to display verified scores and inferences.
3. Open `notebooks/00_results_and_inferences.ipynb` to inspect retained output and a comparison figure.
4. Read `reports/Framework_Results_and_Inferences.pdf` for methods, prompt types, efficiency, results, and limitations.
5. Use the commands in the root README for individual analyses and optional full training.

The shared modules in `src/` contain the 31-tag codebook, validated data loading, agreement, text processing, evaluation, and interpretation. Only `text_clean` is a classification input. Labels are reference targets; TBe/PBu fields remain analysis metadata for tag prediction.
