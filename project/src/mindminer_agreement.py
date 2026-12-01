"""Agreement and directional evaluation for codebook-based annotation.

Rows are aligned by explicit post identifiers. Cohen's kappa is calculated per
tag; undefined constant-label kappas remain NaN. Empty completed annotations
are distinguished from unavailable ratings. No post text is exported.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_fscore_support
from mindminer_codebook import FIELDS, TAGS, LABELS

ABSENT = {"", "not stated", "none", "null", "nan", "n/a", "no labels", "[]", "{}"}


def parse_rating(value, field, blank_is_empty=True):
    """Return a tag set, or None for an unavailable annotation.

    Explicit absence markers always mean an empty set. The blank-cell policy
    must be selected for the supplied annotation format before analysis.
    """
    if pd.isna(value) or not str(value).strip():
        return set() if blank_is_empty else None
    text = str(value).strip().lower()
    if text in ABSENT:
        return set()
    tags = {t.strip() for t in text.replace(",", ";").split(";") if t.strip()}
    unknown = tags - set(TAGS[field])
    if unknown:
        raise ValueError(f"Unknown {field} tags: {sorted(unknown)}")
    return tags


def load_annotations(path, sheet_map, id_columns):
    """Read selected worksheets and index each one by its explicit ID columns.

    Duplicate or missing IDs are rejected. Pair-specific intersections are
    taken during comparison, so an unmatched post is never paired by position.
    """
    frames, audit = {}, []
    for alias, sheet in sheet_map.items():
        frame = pd.read_excel(path, sheet_name=sheet, dtype=object)
        required = set(id_columns) | set(FIELDS)
        if required - set(frame):
            raise ValueError(f"{sheet}: missing columns {sorted(required - set(frame))}")
        frame = frame.dropna(how="all").copy()
        for column in id_columns:
            if frame[column].isna().any():
                raise ValueError(f"{sheet}: missing {column}")
            frame[column] = frame[column].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        if frame.duplicated(id_columns).any():
            raise ValueError(f"{sheet}: duplicate IDs")
        frame = frame.set_index(id_columns)
        frames[alias] = frame
        audit.append({"rater": alias, "worksheet": sheet, "rows": len(frame)})
    for a, b in combinations(frames, 2):
        ia, ib = frames[a].index, frames[b].index
        audit.append({"rater": f"{a} / {b}", "shared_ids": len(ia.intersection(ib)),
                      "a_only_ids": len(ia.difference(ib)), "b_only_ids": len(ib.difference(ia))})
    return frames, pd.DataFrame(audit)


def available_single_fields(frames, requested):
    """Select categorical metadata columns present in every chosen worksheet."""
    return [f for f in requested if all(f in frame for frame in frames.values())]


def _kappa(a, b):
    """Cohen's kappa with an explicit NaN for a zero chance denominator."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return np.nan
    categories = np.union1d(a, b)
    expected = sum(np.mean(a == k) * np.mean(b == k) for k in categories)
    return (float(np.mean(a == b)) - expected) / (1 - expected) if expected < 1 else np.nan


def _paired_sets(frames, a, b, field, blank_is_empty):
    shared = frames[a].index.intersection(frames[b].index, sort=False)
    left = [parse_rating(v, field, blank_is_empty) for v in frames[a].loc[shared, field]]
    right = [parse_rating(v, field, blank_is_empty) for v in frames[b].loc[shared, field]]
    return [(x, y) for x, y in zip(left, right) if x is not None and y is not None]


def calculate_agreement(frames, single_fields=(), blank_is_empty=True, include_fleiss=True):
    """Calculate pairwise categorical/tag kappa and family-level set agreement.

    Mean Jaccard includes jointly empty sets with score 1; an additional
    active-only mean excludes those sets. Macro kappa averages defined tag
    kappas only and reports its denominator. Fleiss uses complete ratings.
    """
    pairwise, summaries, fleiss = [], [], []
    for a, b in combinations(frames, 2):
        common = frames[a].index.intersection(frames[b].index, sort=False)
        for field in single_fields:
            x, y = frames[a].loc[common, field], frames[b].loc[common, field]
            valid = x.notna() & y.notna()
            x, y = x[valid].astype(str), y[valid].astype(str)
            pairwise.append({"annotator_a": a, "annotator_b": b, "field": field,
                             "label": "present" if field != "group" else "category",
                             "n_posts": len(x), "cohen_kappa": _kappa(x, y),
                             "agreement_pct": 100 * np.mean(x.to_numpy() == y.to_numpy())})
        for field in FIELDS:
            pairs = _paired_sets(frames, a, b, field, blank_is_empty)
            kappas, observed = [], set()
            for tag in TAGS[field]:
                x = np.array([tag in u for u, v in pairs], dtype=int)
                y = np.array([tag in v for u, v in pairs], dtype=int)
                kappa = _kappa(x, y)
                kappas.append(kappa)
                if x.sum() or y.sum():
                    observed.add(tag)
                pairwise.append({"annotator_a": a, "annotator_b": b, "field": field,
                                 "label": tag, "n_posts": len(pairs), "cohen_kappa": kappa,
                                 "agreement_pct": 100 * np.mean(x == y) if len(x) else np.nan,
                                 "a_positive_n": int(x.sum()), "b_positive_n": int(y.sum())})
            active = [len(u & v) / len(u | v) for u, v in pairs if u | v]
            n_empty = sum(not (u | v) for u, v in pairs)
            defined = [v for v in kappas if np.isfinite(v)]
            summaries.append({"annotator_a": a, "annotator_b": b, "field": field,
                              "n_posts": len(pairs), "n_both_empty": n_empty,
                              "exact_set_agreement_pct": 100 * np.mean([u == v for u, v in pairs]),
                              "mean_jaccard": (sum(active) + n_empty) / len(pairs) if pairs else np.nan,
                              "n_posts_either_nonempty": len(active),
                              "mean_jaccard_either_nonempty": np.mean(active) if active else np.nan,
                              "macro_mean_label_kappa": np.mean(defined) if defined else np.nan,
                              "n_defined_label_kappas": len(defined),
                              "n_declared_labels": len(TAGS[field]), "n_observed_labels": len(observed)})
    if include_fleiss and len(frames) >= 2:
        aliases = list(frames)
        shared = frames[aliases[0]].index
        for alias in aliases[1:]:
            shared = shared.intersection(frames[alias].index, sort=False)
        for field in [*single_fields, *FIELDS]:
            rows = [frames[a].loc[shared, field].tolist() for a in aliases]
            if field in FIELDS:
                rows = [[parse_rating(v, field, blank_is_empty) for v in row] for row in rows]
                labels = TAGS[field]
            else:
                labels = ["category" if field == "group" else "present"]
            for label in labels:
                ratings = []
                for values in zip(*rows):
                    if any(v is None or (not isinstance(v, set) and pd.isna(v)) for v in values):
                        continue
                    ratings.append([int(label in v) for v in values] if field in FIELDS else [str(v) for v in values])
                if not ratings:
                    continue
                matrix = np.array(ratings)
                categories = np.unique(matrix)
                counts = np.column_stack([(matrix == c).sum(axis=1) for c in categories])
                r = len(aliases)
                per_post = (np.square(counts).sum(axis=1) - r) / (r * (r - 1))
                chance = np.square(counts.sum(axis=0) / counts.sum()).sum()
                fleiss.append({"field": field, "label": label, "n_posts": len(matrix),
                               "n_annotators": r,
                               "fleiss_kappa": (per_post.mean() - chance) / (1 - chance) if chance < 1 else np.nan,
                               "mean_pair_agreement_pct": 100 * per_post.mean(),
                               "all_annotators_agree_pct": 100 * np.mean(counts.max(axis=1) == r)})
    return {"pairwise_kappa": pd.DataFrame(pairwise), "multilabel_summary": pd.DataFrame(summaries),
            "fleiss_kappa": pd.DataFrame(fleiss)}


def compare_models(frames, reference, prediction, single_fields=(), blank_is_empty=True, row_slice=None):
    """Calculate directional precision/recall/F1 using the named reference.

    The combined report uses only posts with complete four-field ratings on
    both sides. Categorical metadata is summarized separately from tag targets.
    """
    common = frames[reference].index.intersection(frames[prediction].index, sort=False)
    if row_slice is not None:
        common = common[slice(*row_slice)]
    rows, label_rows, reports, vectors = [], [], {}, {}
    complete = np.ones(len(common), dtype=bool)
    for field in FIELDS:
        a = [parse_rating(v, field, blank_is_empty) for v in frames[reference].loc[common, field]]
        b = [parse_rating(v, field, blank_is_empty) for v in frames[prediction].loc[common, field]]
        valid = np.array([x is not None and y is not None for x, y in zip(a, b)])
        complete &= valid
        x = np.array([[int(t in (v or set())) for t in TAGS[field]] for v in a])
        y = np.array([[int(t in (v or set())) for t in TAGS[field]] for v in b])
        vectors[field] = (x, y)
        if valid.any():
            p, r, f, sup = precision_recall_fscore_support(x[valid], y[valid], average=None, zero_division=0)
            rows.append({"field": field, "n_posts": int(valid.sum()), "precision_macro": p.mean(),
                         "recall_macro": r.mean(), "f1_macro": f.mean()})
            for t, pp, rr, ff, ss in zip(TAGS[field], p, r, f, sup):
                label_rows.append({"field": field, "label": t, "precision": pp, "recall": rr, "f1": ff, "support": ss})
            reports[field] = classification_report(x[valid], y[valid], target_names=TAGS[field], digits=4, zero_division=0)
    if complete.any():
        x = np.hstack([vectors[f][0][complete] for f in FIELDS])
        y = np.hstack([vectors[f][1][complete] for f in FIELDS])
        reports["all_tags"] = classification_report(x, y, target_names=LABELS, digits=4, zero_division=0)
    for field in single_fields:
        x, y = frames[reference].loc[common, field], frames[prediction].loc[common, field]
        valid = x.notna() & y.notna()
        rows.append({"field": field, "n_posts": int(valid.sum()),
                     "accuracy": np.mean(x[valid].astype(str).to_numpy() == y[valid].astype(str).to_numpy())})
    return {"shared_posts_selected": len(common), "complete_posts_all_tags": int(complete.sum()),
            "summary": pd.DataFrame(rows), "per_label": pd.DataFrame(label_rows), "reports": reports}


def save_agreement(tables, output):
    """Write aggregate agreement tables using stable filenames."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if len(table.columns):
            table.to_csv(output / f"{name}.csv", index=False)


def save_model_comparison(result, output):
    """Write directional aggregate metrics and classification reports."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result["summary"].to_csv(output / "model_field_summary.csv", index=False)
    result["per_label"].to_csv(output / "model_per_label_metrics.csv", index=False)
    for name, report in result["reports"].items():
        (output / f"classification_report_{name}.txt").write_text(report, encoding="utf-8")
