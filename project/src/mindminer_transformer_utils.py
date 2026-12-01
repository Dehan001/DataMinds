"""Isolated 30-target helper for the recorded transformer experiment.

The master project taxonomy has 31 labels. The completed transformer run
excluded the unobserved responses::other output. Loading shared functions in
a private module namespace preserves that recorded target order without
changing the 31-label schema used by traditional models and agreement.
The original run's external helper bytes were not supplied; this compatible
adapter uses the project's documented loading and evaluation implementation.
"""
from pathlib import Path
import importlib.util
from mindminer_codebook import FIELDS, TAGS as MASTER_TAGS

_spec = importlib.util.spec_from_file_location(
    "_mindminer_transformer30_core", Path(__file__).with_name("mindminer_utils.py")
)
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
TAGS = {field: [t for t in tags if not (field == "responses" and t == "other")]
        for field, tags in MASTER_TAGS.items()}
LABELS = [f"{field}::{tag}" for field in FIELDS for tag in TAGS[field]]
_core.TAGS, _core.LABELS = TAGS, LABELS
assert len(LABELS) == 30

find_data_file = _core.find_data_file
load_data = _core.load_data
encode_labels = _core.encode_labels
make_folds = _core.make_folds
save_fold_plan = _core.save_fold_plan
metrics = _core.metrics
write_evaluation = _core.write_evaluation
summarize_cv = _core.summarize_cv
save_json = _core.save_json
save_classification_reports = _core.save_classification_reports
