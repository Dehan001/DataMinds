# MindMiner

Farhan Noor Dehan  
Md. Ehasan Rabbi Pial  
Nasif Raihan

Multilabel classification of psychosocial stressors, relationships, emotions and responses in annotated social media posts.

## Display the completed results

```bash
python -m pip install -r requirements.txt
python scripts/show_results.py
```

The primary comparison uses the two selected completed notebooks: six traditional models and three ten-epoch transformers, all with the same 30 targets. Results and twelve supported inferences are printed on execution. Source scores are imported from printed notebook output; the original prediction CSVs and folds for those runs were not supplied. A separate historical 31-tag experiment retains twelve prediction tables that are independently recomputed and clearly labeled as historical.

## Submission files

| File or folder | Content |
| --- | --- |
| `reports/Framework_Results_and_Inferences.pdf` | Framework, primary results, interpretation, prompt type, efficiency and evidence limits |
| `reports/MindMiner_Documented_Code.pdf` | Matching complete documented Python source and report |
| `notebooks/05_traditional_text_classification.ipynb` | Selected completed six-baseline run with original output |
| `notebooks/06_transformer_text_classification.ipynb` | Selected completed ten-epoch run: BERT, RoBERTa, DistilBERT |
| `notebooks/07_RQ1_Simplified_Codebook.ipynb` | Executed RQ1 analysis with updated taxonomy consistency checks |
| `python/` | Documented Python counterparts of all ten notebooks |
| `results/traditional_completed/` | Primary baseline summaries, printed reports, source and timing provenance |
| `results/transformers/` | Primary transformer summaries, printed reports, memory and timing provenance |
| `results/traditional/` | Separate historical 31-tag experiment and saved predictions |
| `results/archive/transformers_three_epoch/` | Historical three-epoch transformer source and output |
| `docs/prompts/` | Exact annotation/benchmark prefixes and schemas |

## Framework and label counts

The reference workbook contains 3,522 source rows. Deduplication retains 3,519 posts: 2,462 development and 1,057 test. The master codebook declares 31 tags (10 stressors, 7 relationships, 8 emotions and 6 responses). Both selected classifier notebooks omit the entirely unobserved `responses::other` target and use 30 outputs directly. Agreement and RQ1 retain the declared taxonomy; RQ1 support rules exclude unobserved regression predictors.

Only `text_clean` is a classification feature. References supply tag targets; TBe/PBu and group values are metadata. Historical review flags remain preserved in the source workbook and are not evidence of completed adjudication.

## Model display and optional training

```bash
python python/05_traditional_text_classification.py
python python/06_transformer_text_classification.py
```

These commands display completed results without fitting. Add `--train` for a fresh experiment after installing the corresponding optional requirements. Baselines perform 36 pipeline fits; transformers perform 18 fits of ten epochs. Training writes the corresponding result directory, so retain a separate project copy when reproducing recorded experiments.

| Experiment | Additional requirements |
| --- | --- |
| Traditional fitting | `requirements-traditional.txt` |
| Transformer fitting | `requirements-transformers.txt`, appropriate PyTorch build and pretrained weights |
| Phrase analysis | `requirements-extended.txt` and `python -m spacy download en_core_web_sm` |
| Prompted-model benchmark | `requirements-ollama.txt`, running Ollama service and configured models |
| Demographic analyses | Extended requirements and the separate manual age/gender CSV |

## Executed analyses

```bash
python scripts/prepare_dataset.py
python scripts/execute_notebook.py notebooks/00_results_and_inferences.ipynb
python scripts/execute_notebook.py notebooks/07_RQ1_Simplified_Codebook.ipynb
```

The local executor retains actual outputs and stops on errors. Modeling notebooks retain their supplied original output and execution counts; local analyses retain their own execution records. Original source bytes are archived separately from portable path adaptations. Each printed Python source file is identified by SHA256 in `reports/source_manifest.json`.

## Principal findings

RoBERTa leads transformer development macro F1 (0.596960 +/- 0.010457); test macro F1 is 0.631895 and micro F1 is 0.698482. Logistic Regression leads baseline development macro F1 (0.463888 +/- 0.010672); test macro F1 is 0.486900 and micro F1 is 0.618355. The combined nine-model ranking is descriptive across recorded experiments. See the report for rare-label limitations, source precision, timing, reference provenance and corpus-level RQ1 interpretation.
