# Programs

| Program | Purpose |
| --- | --- |
| `prepare_dataset.py` | Export the reference worksheet and record source/flag provenance |
| `show_results.py` | Verify retained predictions, display scores, and print supported inferences |
| `execute_notebook.py` | Execute actual notebook cells in a fresh local IPython process; preserve outputs |
| `annotate_posts.py` | Run codebook-based zero-shot annotation with evidence quotes and review notes |
| `evaluate_ollama_llms.py` | Run schema-constrained zero-shot classification with Mistral, Gemma, and Llama |
| `import_transformer_results.py` | Import completed transformer notebook output, original source and provenance without executing training |
| `build_submission.py` | Build the framework report and matching complete Python listing |

Run all commands from the project root. Full model experiments require their optional dependencies and model weights. Exact prompt prefixes and schemas are in `docs/prompts/`. See the root README and `docs/FRAMEWORK_RESULTS_INFERENCES.md` for execution commands, model settings, efficiency, and interpretation.

The annotation program accepts `--data-dir data/splits --output data/raw/new_labels.csv`. It uses five attempts per post by default; `--max-attempts 0` enables unbounded retries. Annotation output contains evidence strings; benchmark output contains only the four tag arrays. Both use fixed instructions and definitions without labeled demonstrations.
