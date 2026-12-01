"""Concise, data-backed interpretations displayed by analysis notebooks."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def display_inferences(section):
    """Print observations with their denominators and interpretation limits."""
    print("\nRESULTS AND INFERENCES\n")
    if section in {"human_agreement", "human_qwen_agreement"}:
        frame = pd.read_csv(ROOT / "results/agreement" / section / "multilabel_summary.csv")
        for field in frame.field.unique():
            sub = frame.loc[frame.field.eq(field)]
            values = sub.exact_set_agreement_pct
            print(f"{field}: exact-set agreement ranges from {values.min():.1f}% to {values.max():.1f}% across the displayed pairs; paired posts range {int(sub.n_posts.min())}-{int(sub.n_posts.max())}.")
        print("Agreement varies by field and annotator pair. Kappa is undefined when chance agreement is 1; undefined tags are excluded from the mean kappa and counted separately.")
        print("TBe/PBu values were inherited from the source data. Their perfect agreement does not demonstrate independent reannotation of those outcomes.")
        if section == "human_qwen_agreement":
            print("Qwen is the supplied model-reference worksheet. Directional scores use the explicitly named human or model reference; neither comparison establishes an independently adjudicated ground truth.")
    elif section == "eda":
        lengths = pd.read_csv(ROOT / "results/eda/text_lengths.csv")
        counts = lengths.word_count
        print(f"The descriptive view contains {len(counts):,} posts; median length is {counts.median():.0f} words, mean {counts.mean():.1f}, and maximum {counts.max():,}.")
        print("The difference between mean and median should be considered when assessing long-post truncation. Word frequency and TF-IDF describe lexical content; they do not measure model importance or causal risk.")
    elif section == "rq1":
        frame = pd.read_csv(ROOT / "results/rq1/01_prevalence_by_group.csv")
        for field in frame.field.unique():
            row = frame.loc[frame.field.eq(field)].sort_values("total_n", ascending=False).iloc[0]
            print(f"Most prevalent {field} tag: {row.tag}, {int(row.total_n):,} posts ({row.total_pct:.1f}%).")
        print("Prevalence denominators include all analyzed posts in each TBe/PBu group. Multinomial relative risk ratios compare group membership with Neither after adjustment for the other included tags and log post length.")
        print("FDR-adjusted significance describes association in this annotated corpus; it does not establish temporal order, causality, diagnosis, or population prevalence.")
    else:
        raise ValueError(f"Unknown findings section: {section}")
