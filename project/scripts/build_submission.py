"""Build the framework/results report and a matching complete Python listing.

Usage: python scripts/build_submission.py
Requires reportlab, pypdf, matplotlib, and the completed aggregate results.
Source hashes identify the exact Python files printed in the code PDF.
This program reads aggregate tables only; it does not train models or send data.
"""
from pathlib import Path
import hashlib
import html
import json
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, Preformatted, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ASSETS = REPORTS / "assets"
INK = colors.HexColor("#1d3442")
TEAL = colors.HexColor("#356273")
MONO_FONT = "Courier"
font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
if font_path.is_file():
    pdfmetrics.registerFont(TTFont("SourceMono", str(font_path)))
    MONO_FONT = "SourceMono"
font_root = Path("/usr/share/fonts/truetype/dejavu")
BODY_FONT, BOLD_FONT = "Helvetica", "Helvetica-Bold"
if (font_root / "DejaVuSans.ttf").is_file():
    pdfmetrics.registerFont(TTFont("BodySans", str(font_root / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("BodySansBold", str(font_root / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("BodySans", normal="BodySans", bold="BodySansBold")
    BODY_FONT, BOLD_FONT = "BodySans", "BodySansBold"


def markdown_table(headers, rows):
    """Format an exact mapping or comparison as a Markdown table."""
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def comparison_figure(table):
    """Plot development and test macro F1 with distinct evaluation roles."""
    order = table.iloc[::-1]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    bar_colors = ["#725a90" if family == "Transformer" else "#356273" for family in order.family]
    axes[0].barh(y, order.cv_macro_f1_30, xerr=order.cv_macro_f1_sd_30, color=bar_colors, capsize=3)
    axes[1].barh(y, order.test_macro_f1_30, color=bar_colors)
    axes[0].set_yticks(y, order.model)
    largest = max(order.test_macro_f1_30.max(), (order.cv_macro_f1_30 + order.cv_macro_f1_sd_30).max())
    upper = min(1.0, np.ceil((largest + 0.03) * 10) / 10)
    for ax, title in zip(axes, ["Development: selection", "Test: final reporting"]):
        ax.set(xlim=(0, upper), xlabel="Macro F1 (same 30 observed tags)", title=title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.text(0.51, 0.01, "Teal: traditional / Purple: transformer", ha="center", fontsize=8)
    fig.subplots_adjust(bottom=0.13)
    fig.savefig(ASSETS / "verified_model_comparison.png", dpi=190, facecolor="white")
    plt.close(fig)


def build_narrative():
    """Build current narrative from the two selected completed model runs."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from mindminer_report_content import build_report_markdown
    return build_report_markdown(ROOT, markdown_table, comparison_figure)


def markup(text):
    """Escape Markdown text and apply minimal inline formatting for PDF prose."""
    value = html.escape(text)
    value = re.sub(r'`([^`]+)`', lambda m: f'<font name="{MONO_FONT}">{m.group(1)}</font>', value)
    value = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', value)
    return value


def report_pdf(markdown, destination):
    """Render prose, exact tables, commands and figures without clipping."""
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Body", fontName=BODY_FONT, fontSize=9.2, leading=13.2,
                              textColor=INK, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle(name="Cell", parent=styles["Body"], fontSize=7.8, leading=10.5, spaceAfter=0))
    styles.add(ParagraphStyle(name="CodeSmall", fontName=MONO_FONT, fontSize=7.5, leading=10, spaceAfter=9))
    for name, size, leading in [("Title", 27, 31), ("Heading1", 18, 22), ("Heading2", 12.5, 16)]:
        styles[name].fontName = BOLD_FONT
        styles[name].fontSize, styles[name].leading = size, leading
        styles[name].textColor = INK
        styles[name].spaceBefore = 12
        styles[name].spaceAfter = 9
    lines = markdown.splitlines()
    story, i = [], 0
    width = A4[0] - 84
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            block, i = [], i + 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.extend(textwrap.wrap(lines[i], width=94, replace_whitespace=False, drop_whitespace=False) or [""])
                i += 1
            story.append(KeepTogether([Preformatted("\n".join(block), styles["CodeSmall"])]))
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                parts = [v.strip() for v in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", p) for p in parts):
                    rows.append(parts)
                i += 1
            n = len(rows[0])
            weights = {2: [0.26, 0.74], 3: [0.23, 0.38, 0.39], 4: [0.18, 0.45, 0.17, 0.20], 5: [0.32, 0.17, 0.13, 0.19, 0.19]}.get(n, [1 / n] * n)
            if n == 5 and rows[0][0].startswith("Model"):
                weights = [0.30, 0.19, 0.13, 0.19, 0.19]
            if n == 5 and rows[0][0].startswith("Group"):
                weights = [0.22, 0.28, 0.12, 0.21, 0.17]
            data = [[Paragraph(markup(cell), styles["Cell"]) for cell in row] for row in rows]
            table = Table(data, colWidths=[width * w for w in weights], repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e1eaed")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f8")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, TEAL),
            ]))
            story.extend([table, Spacer(1, 9)])
            continue
        match = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', line)
        if match:
            path = (ROOT / 'docs' / match.group(2)).resolve()
            image = ImageReader(str(path))
            w, h = image.getSize()
            story.append(Image(str(path), width=width, height=width * h / w))
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(markup(line[2:]), styles["Title"]))
            i += 1
            continue
        if line.startswith("## "):
            story.append(Paragraph(markup(line[3:]), styles["Heading2"]))
            i += 1
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "```", "![")):
            paragraph.append(lines[i])
            i += 1
        story.append(Paragraph(markup(" ".join(paragraph)), styles["Body"]))

    def page(c, doc):
        c.saveState()
        c.setStrokeColor(colors.HexColor("#d6e0e4"))
        c.line(42, 37, A4[0] - 42, 37)
        c.setFont(BODY_FONT, 7)
        c.setFillColor(INK)
        c.drawString(42, 25, "MINDMINER | Framework, Results, and Inferences")
        c.drawRightString(A4[0] - 42, 25, str(doc.page))
        c.restoreState()

    document = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=42, rightMargin=42,
                                 topMargin=37, bottomMargin=49, title="MindMiner: Framework, Results, and Inferences",
                                 author="DataMinds", pageCompression=1)
    document.build(story, onFirstPage=page, onLaterPages=page)


def source_pdf(manifest, destination):
    """Print every source line with stable line numbers and source-file hashes."""
    size = landscape(A4)
    c = canvas.Canvas(str(destination), pagesize=size, pageCompression=1)
    c.setTitle("MindMiner: Complete Documented Python Source")
    c.setAuthor("DataMinds")
    page_number = 0
    for file_number, item in enumerate(manifest, 1):
        source = (ROOT / item["path"]).read_text()
        chunks = []
        for number, line in enumerate(source.splitlines(), 1):
            pieces = textwrap.wrap(line.expandtabs(4), width=166, replace_whitespace=False,
                                   drop_whitespace=False, break_on_hyphens=False) or [""]
            chunks.extend([(str(number) if k == 0 else "+", piece) for k, piece in enumerate(pieces)])
        for start in range(0, len(chunks), 49):
            page_number += 1
            c.setFillColor(INK)
            c.setFont(BOLD_FONT, 10)
            c.drawString(36, size[1] - 29, item["path"])
            c.setFont(BODY_FONT, 7)
            c.drawString(36, size[1] - 42, "SHA256 " + item["sha256"])
            if start == 0:
                c.bookmarkPage("source_" + str(file_number))
                c.addOutlineEntry(item["path"], "source_" + str(file_number), level=0)
            c.setStrokeColor(colors.HexColor("#cad8de"))
            c.line(36, size[1] - 49, size[0] - 36, size[1] - 49)
            y = size[1] - 65
            for label, line in chunks[start:start + 49]:
                c.setFont(MONO_FONT, 7.1)
                c.setFillColor(colors.HexColor("#667b87"))
                c.drawRightString(58, y, label)
                c.setFillColor(INK)
                c.drawString(67, y, line)
                y -= 9.5
            c.setFont(BODY_FONT, 7)
            c.drawString(36, 21, "MINDMINER | Python source | + denotes a visual continuation of the same source line")
            c.drawRightString(size[0] - 36, 21, f"Source listing {page_number}")
            c.showPage()
    c.save()


def main():
    """Build both PDFs and retain a source-file manifest for exact matching."""
    REPORTS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    markdown = build_narrative()
    (ROOT / "docs/FRAMEWORK_RESULTS_INFERENCES.md").write_text(markdown)
    report_pdf(markdown, REPORTS / "Framework_Results_and_Inferences.pdf")
    paths = [*sorted((ROOT / "python").glob("*.py")), *sorted((ROOT / "src").glob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    manifest = [{"path": str(f.relative_to(ROOT)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                 "lines": len(f.read_text().splitlines())} for f in paths]
    (REPORTS / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    temporary = REPORTS / "_source_listing.pdf"
    source_pdf(manifest, temporary)
    writer = PdfWriter()
    writer.append(str(REPORTS / "Framework_Results_and_Inferences.pdf"))
    writer.append(str(temporary))
    writer.add_metadata({"/Title": "MindMiner: Documented Python Code, Results and Inferences", "/Author": "DataMinds"})
    with (REPORTS / "MindMiner_Documented_Code.pdf").open("wb") as output:
        writer.write(output)
    temporary.unlink()
    print("Framework report pages:", len(PdfReader(REPORTS / "Framework_Results_and_Inferences.pdf").pages))
    print("Complete code PDF pages:", len(PdfReader(REPORTS / "MindMiner_Documented_Code.pdf").pages))
    print("Python files printed:", len(manifest), "| Source lines:", sum(v['lines'] for v in manifest))


if __name__ == "__main__":
    main()
