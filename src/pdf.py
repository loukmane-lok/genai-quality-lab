"""Generate quality inspection PDF reports.

Provides text cleaning and PDF construction helpers using fpdf.
"""

from fpdf import FPDF

PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                             "–": "-", "—": "-", "•": "-", "…": "..."})


def clean(text):
    """The built-in PDF fonts only support Latin-1."""
    text = text.translate(PUNCTUATION).replace("**", "")
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf(summary, table, analysis, footer):
    pdf = FPDF()
    pdf.add_page()

    def write(text, size=10, style=""):
        pdf.set_font("helvetica", style, size)
        pdf.multi_cell(0, size * 0.55, clean(text), new_x="LMARGIN", new_y="NEXT")

    write("Quality Inspection Report", 18, "B")
    pdf.ln(4)
    write("Inspected image", 13, "B")
    write(summary)
    pdf.ln(4)

    write("Experiment results", 13, "B")
    pdf.set_font("helvetica", "", 8)
    with pdf.table() as grid:
        for line in table.splitlines():
            if line.startswith("|---"):
                continue
            row = grid.row()
            for cell in line.strip("|").split("|"):
                row.cell(clean(cell.strip()))
    pdf.ln(4)

    for line in analysis.splitlines():
        if line.startswith("#"):
            write(line.lstrip("# "), 13, "B")
        elif line.strip():
            write(line)
        else:
            pdf.ln(3)
    pdf.ln(6)
    write(footer, 8, "I")
    return bytes(pdf.output())