"""Build the three fictional PDF fixtures. No real listings or student data."""

from io import BytesIO
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

NOTICES = {
    "Lakeview": (
        "Data Science Internship",
        [
            (
                "Programme details",
                [
                    "This internship is based in Pune.",
                    "The monthly stipend is INR 15,000.",
                ],
            ),
            (
                "Eligibility and dates",
                [
                    "Final-year B.Tech students are eligible to apply.",
                    "The application deadline is 15 January 2027.",
                ],
            ),
        ],
    ),
    "Orchid": (
        "Machine Learning Internship",
        [
            (
                "Eligibility",
                [
                    "Only candidates who have completed their degree may apply.",
                    "Final-year students are not eligible.",
                ],
            ),
            (
                "Programme details",
                [
                    "The internship lasts six months.",
                    "The monthly stipend is INR 20,000.",
                ],
            ),
        ],
    ),
    "Summit": (
        "Software Internship",
        [
            (
                "Requirements and dates",
                [
                    "Applicants must know Python.",
                    "The application deadline is 2 February 2027.",
                ],
            ),
        ],
    ),
}


def make_sample(name: str) -> bytes:
    role, pages = NOTICES[name]
    data = BytesIO()
    pdf = canvas.Canvas(data, pagesize=A4, invariant=1)
    pdf.setTitle(f"{name} | {role} (fictional)")
    pdf.setAuthor("Internship Eligibility Assistant")
    for number, (title, sentences) in enumerate(pages, 1):
        pdf.setFillColor(HexColor("#153d36"))
        pdf.rect(0, 640, A4[0], A4[1] - 640, fill=1, stroke=0)
        pdf.setFillColor(HexColor("#d3f599"))
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(46, 790, "FICTIONAL NOTICE   /   FOR TESTING ONLY")
        pdf.setFillColor(HexColor("#ffffff"))
        pdf.setFont("Helvetica-Bold", 34)
        pdf.drawString(46, 727, name)
        pdf.setFont("Helvetica", 19)
        pdf.drawString(46, 690, role)
        pdf.setFillColor(HexColor("#153d36"))
        pdf.setFont("Helvetica-Bold", 23)
        pdf.drawString(46, 565, title)
        pdf.setFont("Helvetica", 15)
        y = 515
        for sentence in sentences:
            for line in simpleSplit(sentence, "Helvetica", 15, 500):
                pdf.drawString(46, y, line)
                y -= 24
            y -= 16
        pdf.setStrokeColor(HexColor("#c5d1cb"))
        pdf.line(46, 96, 549, 96)
        pdf.setFont("Helvetica", 11)
        pdf.drawString(46, 68, "Sample document")
        pdf.drawRightString(549, 68, f"Page {number} of {len(pages)}")
        pdf.showPage()
    pdf.save()
    return data.getvalue()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "samples"
    folder.mkdir(exist_ok=True)
    for name in NOTICES:
        (folder / f"{name}.pdf").write_bytes(make_sample(name))
