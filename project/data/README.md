# Dataset and annotation provenance

The source is `processed&annotations/final_dataset.xlsx`. Its `ground_truth` worksheet contains 3,522 rows; independent human worksheets contain 300 posts each. The `agreement_version` worksheet is a separate reference version and must not be described as an independently adjudicated gold standard without supporting documentation.

`processed/final_dataset.csv` exports the exact 11 modeling columns: post_id, orig_row_id, split, text_clean, belong, burden, group, stressors, relationships, emotions, responses. It preserves supplied text and labels. `scripts/prepare_dataset.py` recreates this export and records source hashes and historical review-flag counts. The shared loader removes three consistent duplicate texts, retaining test copies when duplicates cross partitions.

| Field | Purpose |
| --- | --- |
| text_clean | Sole text-classification input |
| Four tag families | Reference targets; multiple tags separated by semicolons |
| belong, burden, group | Original TBe/PBu metadata for subgroup analysis and fold balancing |
| post_id, orig_row_id, split | Alignment, provenance, and original partitions |

The codebook declares 31 tags (10/7/8/6). `not stated`, an empty completed field, and explicit absence markers encode no selected tag; they are not additional labels. Unavailable annotation must be distinguished by the selected blank-cell policy. Unknown tags and conflicting duplicate annotations raise errors.

The original workbook contains 508 historically review-flagged rows. The primary 11-column export retains them to reproduce the supplied experiment. That export contains no review columns; it is not evidence of completed adjudication. The workbook preserves review metadata and evidence for inspection.
