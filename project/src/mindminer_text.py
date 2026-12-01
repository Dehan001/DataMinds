"""Text cleaning from the original preprocessing experiment; descriptive EDA.
Cleaning preserves source columns and does not modify reference labels.
"""
import html
import re
import unicodedata
from html.parser import HTMLParser

import pandas as pd
from ftfy import fix_text


_TAGS = set("""a abbr article aside b blockquote body br caption code dd del
div dl dt em figcaption figure footer h1 h2 h3 h4 h5 h6 head header hr html
i img li main nav ol p pre s script section small span strong style sub sup
table tbody td th thead title tr u ul""".split())
_BLOCKS = set("""article aside blockquote br dd div dl dt figure footer h1 h2
h3 h4 h5 h6 header hr li main nav ol p pre section table td th tr ul""".split())
_HTML_TAG = re.compile(
    r"</?(?:" + "|".join(sorted(_TAGS)) + r")\b[^>]*>", re.IGNORECASE
)
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_HANDLE = re.compile(r"(?<!\w)(?:/?u/[A-Za-z0-9_-]+|@[A-Za-z0-9_]+)")
_MARKDOWN_LINK = re.compile(r"!?\[([^\]]*)\]\((?:https?://|www\.)[^\s)]*\)")
_RESIDUAL_ENCODING = re.compile(r"\ufffd|‚Ä|â€|ðŸ|Ã[\u0080-\u00bf]|Â[\u0080-\u00bf]")


class _HTMLText(HTMLParser):
    """Extract visible text, keeping unknown angle-bracketed expressions."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self.hidden += 1
        if self.hidden:
            return
        if tag in _BLOCKS:
            self.parts.append(" ")
        elif tag == "img":
            self.parts.append(" " + (dict(attrs).get("alt") or "") + " ")
        elif tag not in _TAGS:
            self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head"}:
            self.hidden = max(0, self.hidden - 1)
        elif not self.hidden:
            if tag in _BLOCKS:
                self.parts.append(" ")
            elif tag not in _TAGS:
                self.parts.append("</" + tag + ">")

    def handle_data(self, value):
        if not self.hidden:
            self.parts.append(value)


def clean_text(value):
    """Repair common encoding/HTML artifacts and invisible formatting.

    Missing or non-string entries become empty only in the new columns.
    ZWJ/ZWNJ and combining marks are retained for emoji and non-Latin scripts.
    Unknown words, acronyms, slang, and spelling remain unchanged.
    """
    if not isinstance(value, str):
        return ""
    if value.strip().lower() in {"[deleted]", "[removed]"}:
        return ""

    text = fix_text(value, unescape_html=False, remove_control_chars=False)
    # Decode HTML entities, including common double-encoded &amp;amp; forms.
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = fix_text(text, unescape_html=False, remove_control_chars=False)

    if _HTML_TAG.search(text):
        parser = _HTMLText()
        parser.feed(text)
        parser.close()
        text = "".join(parser.parts)

    chars = []
    for char in text:
        category = unicodedata.category(char)
        if char == "\u200b":  # zero-width space: keep a word boundary
            chars.append(" ")
        elif char.isspace() or category in {"Cc", "Cs"}:
            chars.append(" ")
        elif category == "Cf" and char not in {"\u200c", "\u200d"}:
            continue  # BOM, soft hyphen, bidi controls, word joiner, etc.
        else:
            chars.append(char)

    text = unicodedata.normalize("NFC", "".join(chars))
    return re.sub(r"\s+", " ", text).strip()


def analysis_text(cleaned, abbreviations=None):
    """Make a lowercase view; optional expansions must be user-confirmed.

    Punctuation, negation, numbers, and emoji remain. Do not generate n-grams
    across different rows. Use text_clean for reading and semantic analysis.
    """
    text = _MARKDOWN_LINK.sub(r"\1", cleaned)
    text = _EMAIL.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _HANDLE.sub(" ", text)

    if abbreviations:
        mapping = {str(key).lower(): str(value) for key, value in abbreviations.items()}
        if any(not key for key in mapping):
            raise ValueError("Abbreviation keys must not be empty.")
        pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(
                re.escape(key) for key in sorted(mapping, key=len, reverse=True)
            ) + r")(?!\w)",
            re.IGNORECASE,
        )
        text = pattern.sub(lambda match: mapping[match.group().lower()], text)

    return re.sub(r"\s+", " ", text).strip().lower()


def preprocess_dataframe(data, source="text_original", abbreviations=None):
    """Return a copy with two text views and explicit review reasons.

    No rows are dropped, reindexed, or reordered; the source stays unchanged.
    needs_review flags invalid/empty text and possible unrepaired encoding,
    not whether the meaning or a clinical risk level is clear or unclear.
    Duplicate flags mark all nonempty copies; no deduplication is automatic.
    """
    if source not in data.columns:
        raise KeyError(f"Column {source!r} was not found.")
    outputs = {
        "text_clean", "text_analysis", "clean_is_empty", "is_duplicate_clean",
        "needs_review", "review_reason", "encoding_artifacts", "analysis_is_empty",
    }
    if source in outputs:
        raise ValueError("Use the original source column, not an output column.")

    result = data.copy()
    result["text_clean"] = result[source].map(clean_text)
    result["text_analysis"] = result["text_clean"].map(
        lambda value: analysis_text(value, abbreviations)
    )
    return refresh_review_flags(result)


def refresh_review_flags(data):
    """Recompute review flags from the current cleaned columns.

    Use this after editing cleaned text, or to inspect an older needs_review
    flag. The text columns and row order are preserved. An absent encoding
    match alone never implies that a post is empty.
    """
    for column in ("text_clean", "text_analysis"):
        if column not in data.columns:
            raise KeyError(f"Column {column!r} was not found. Run preprocessing first.")

    result = data.copy()
    cleaned = result["text_clean"].map(lambda value: value if isinstance(value, str) else "")
    analysis = result["text_analysis"].map(lambda value: value if isinstance(value, str) else "")
    artifacts = cleaned.map(lambda value: tuple(dict.fromkeys(_RESIDUAL_ENCODING.findall(value))))
    checks = {
        "empty cleaned text": cleaned.str.strip().eq(""),
        "empty analysis text": analysis.str.strip().eq(""),
        "possible encoding artifact": artifacts.map(bool),
    }
    reasons = pd.Series("", index=result.index, dtype=object)
    needs_review = pd.Series(False, index=result.index, dtype=bool)
    for reason, mask in checks.items():
        reasons = reasons + mask.map({True: reason + "; ", False: ""})
        needs_review = needs_review | mask

    result["clean_is_empty"] = checks["empty cleaned text"]
    result["analysis_is_empty"] = checks["empty analysis text"]
    result["is_duplicate_clean"] = (
        ~result["clean_is_empty"] & cleaned.duplicated(keep=False)
    )
    result["needs_review"] = needs_review
    result["text_needs_review"] = needs_review
    result["review_reason"] = reasons.str.rstrip("; ").replace("", "no current issue")
    result["encoding_artifacts"] = artifacts
    return result


def visualize_text(text, top_n=20, max_cloud_words=100, extra_stopwords=(),
                   output_dir="results/eda", font_path=None):
    """Display and save descriptive lexical summaries for nonempty posts.

    Word frequency counts occurrences; mean TF-IDF gives each post equal
    weight. These are descriptive summaries, not causal effects or classifier
    feature importance. No original text or evidence quotes are exported.
    """
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, ENGLISH_STOP_WORDS
    from wordcloud import WordCloud

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text = pd.Series(text).fillna("").astype(str)
    text = text[text.str.strip().ne("")]
    if text.empty:
        raise ValueError("At least one nonempty post is required for EDA.")
    stopwords = sorted((set(ENGLISH_STOP_WORDS) | set(extra_stopwords)) - {"no", "not", "nor", "never"})
    vectorizer = CountVectorizer(stop_words=stopwords, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
    counts = vectorizer.fit_transform(text)
    terms = vectorizer.get_feature_names_out()
    frequencies = np.asarray(counts.sum(axis=0)).ravel()
    weights = np.asarray(TfidfTransformer().fit_transform(counts).mean(axis=0)).ravel()
    word_frequency = pd.DataFrame({"word": terms, "count": frequencies}).sort_values("count", ascending=False)
    tfidf = pd.DataFrame({"term": terms, "mean_tfidf": weights}).sort_values("mean_tfidf", ascending=False)
    lengths = text.str.split().str.len().rename("word_count")
    summary = lengths.describe()
    tables = {"word_frequency": word_frequency, "tfidf_keywords": tfidf,
              "text_lengths": lengths.to_frame(), "text_length_summary": summary}
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=name == "text_length_summary")
    for table, x, y, title, filename in [
        (word_frequency.head(top_n), "word", "count", "Most frequent words", "word_frequency"),
        (tfidf.head(top_n), "term", "mean_tfidf", "Highest mean TF-IDF", "tfidf_keywords"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(table[x].iloc[::-1], table[y].iloc[::-1], color="#356273")
        ax.set_title(title)
        ax.set_xlabel(y.replace("_", " "))
        fig.tight_layout()
        fig.savefig(output_dir / f"{filename}.png", dpi=150)
        plt.show()
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(lengths, bins=50, color="#356273")
    ax.set(xlabel="Words per post", ylabel="Post count", title="Post length distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "text_length_histogram.png", dpi=150)
    plt.show()
    plt.close(fig)
    cloud = WordCloud(width=1200, height=600, background_color="white", max_words=max_cloud_words,
                      font_path=font_path, random_state=42).generate_from_frequencies(dict(zip(terms, frequencies)))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "word_cloud.png", dpi=150)
    plt.show()
    plt.close(fig)
    return tables


