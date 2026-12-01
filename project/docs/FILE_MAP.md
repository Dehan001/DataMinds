# File map

| Path | Role |
| --- | --- |
| `data/processed&annotations/final_dataset.xlsx` | Source workbook, human sheets, reference annotations, evidence, and review metadata |
| `data/processed/final_dataset.csv` | Exact 11-column modeling export |
| `notebooks/00_results_and_inferences.ipynb` | Executed aggregate result display |
| `notebooks/01_*.ipynb`, `02_*.ipynb` | Human and human/Qwen agreement |
| `notebooks/03_*.ipynb`, `04_*.ipynb` | EDA and optional spaCy phrase analysis |
| `notebooks/05_*.ipynb` | Selected completed traditional output; historical prediction audit stored separately |
| `notebooks/06_*.ipynb` | Completed supplied transformer run, portable training code and documented inferences |
| `results/transformers/` | Selected ten-epoch printed summaries, reports, memory/time telemetry and provenance |
| `notebooks/07_*.ipynb` | Executed RQ1 prevalence and multinomial regression |
| `notebooks/08_*.ipynb`, `09_*.ipynb` | Historical demographic analyses requiring separate manual data |
| `python/` | Corresponding documented Python programs |
| `scripts/` | Dataset preparation, result verification, notebook execution, and annotation/LLM programs |
| `src/` | Reusable codebook, validation, metrics, agreement, text, and findings |
| `reports/` | Framework/results report, code PDF, and source manifest |
| `docs/prompts/` | Exact prompt prefixes and schemas |
