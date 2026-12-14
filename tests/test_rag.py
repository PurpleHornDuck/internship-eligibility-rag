"""Offline regression tests, including documents outside the demo dataset."""

import unittest
from io import BytesIO
from pathlib import Path

from pypdf import PdfWriter
from reportlab.pdfgen import canvas

from evaluate import CASES
from rag import (
    MAX_BYTES,
    NOT_STATED,
    Assistant,
    Passage,
    compose,
    normalize,
    read_notice,
    split_page,
)

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def pdf_bytes(*pages):
    out = BytesIO()
    writer = canvas.Canvas(out)
    for text in pages:
        for i, line in enumerate(text.splitlines()):
            writer.drawString(40, 700 - 25 * i, line)
        writer.showPage()
    writer.save()
    return out.getvalue()


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {
            p.name: Assistant(read_notice(p.name, p.read_bytes()))
            for p in SAMPLES.glob("*.pdf")
        }

    def test_portfolio_cases(self):
        for name, question, page, expected in CASES:
            with self.subTest(name=name, question=question):
                doc = self.docs[name]
                got = doc.ask(question)
                self.assertEqual((got.file, got.page), (name, page))
                self.assertIn(expected, got.answer.lower())
                if page:
                    self.assertIn(Passage(page, got.evidence), doc.notice.passages)
                else:
                    self.assertEqual(got.evidence, "")

    def test_missing_qualifiers(self):
        for q in [
            "Can second-year students apply?",
            "Can BSc students apply?",
            "Is the internship remote?",
            "What is the application fee?",
            "What is the minimum CGPA for final-year students?",
            "When is the interview?",
            "How can I apply?",
        ]:
            with self.subTest(question=q):
                result = self.docs["Lakeview.pdf"].ask(q)
                self.assertEqual(result.answer, NOT_STATED)
                self.assertIsNone(result.page)

    def test_aliases(self):
        self.assertIn(
            "Yes.", self.docs["Lakeview.pdf"].ask("Can 8th sem students apply?").answer
        )
        self.assertIn(
            "six months",
            self.docs["Orchid.pdf"].ask("How long is the internship?").answer,
        )
        self.assertIn(
            "Python", self.docs["Summit.pdf"].ask("What skills are required?").answer
        )
        self.assertIn(
            "20,000", self.docs["Orchid.pdf"].ask("What is the salary?").answer
        )

    def test_unseen_document_and_blank_page(self):
        raw = pdf_bytes(
            "", "The stipend is INR 9,200 per month.\nApplications close 10 May 2028."
        )
        doc = Assistant(read_notice("Other.pdf", raw))
        self.assertEqual(doc.notice.blank_pages, (1,))
        result = doc.ask("What is the application deadline?")
        self.assertEqual(
            (result.page, result.evidence), (2, "Applications close 10 May 2028.")
        )
        self.assertIn("9,200", doc.ask("What is the stipend?").answer)

    def test_ambiguous_rule(self):
        text = "Final-year students may apply only if they have no backlogs."
        result = Assistant(read_notice("A.pdf", pdf_bytes(text))).ask(
            "Can final-year students apply?"
        )
        self.assertEqual(result.answer, text)

    def test_repeated_names_are_isolated(self):
        for amount in [12000, 19000]:
            doc = Assistant(
                read_notice("Same.pdf", pdf_bytes(f"The stipend is INR {amount}."))
            )
            self.assertIn(str(amount), doc.ask("Stipend?").answer)

    def test_empty_or_overlong_question(self):
        for question in [" ", "x" * 301]:
            with self.assertRaises(ValueError):
                self.docs["Lakeview.pdf"].ask(question)


class InputTests(unittest.TestCase):
    def test_blank_scan(self):
        with self.assertRaisesRegex(ValueError, "OCR"):
            read_notice("Blank.pdf", pdf_bytes(""))

    def test_invalid_file(self):
        for filename, data in [
            ("wrong.txt", pdf_bytes("hello")),
            ("bad.pdf", b"broken"),
            ("huge.pdf", b"x" * (MAX_BYTES + 1)),
        ]:
            with self.assertRaises(ValueError):
                read_notice(filename, data)

    def test_locked_pdf(self):
        stream = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(300, 300)
        writer.encrypt("sample")
        writer.write(stream)
        with self.assertRaisesRegex(ValueError, "password"):
            read_notice("Locked.pdf", stream.getvalue())

    def test_chunk_overlap_and_wrapping(self):
        parts = list(split_page(" ".join(f"word{i}" for i in range(140))))
        self.assertEqual(parts[0].split()[-20:], parts[1].split()[:20])
        self.assertEqual(
            list(split_page("Stipend:\nINR 17,000.")), ["Stipend: INR 17,000."]
        )


class VerificationTests(unittest.TestCase):
    def test_reject_incomplete_date(self):
        evidence = "The application deadline is 3 March 2027."
        for output in ["2027", "4 March 2027", "March 2027", ""]:
            self.assertEqual(compose("deadline", evidence, output)[0], evidence)
        self.assertEqual(
            compose("deadline", evidence, "3 March 2027"), ("3 March 2027", "FLAN-T5")
        )

    def test_reject_wrong_polarity(self):
        q = normalize("Can final-year students apply?")
        text = "Final-year students are not eligible."
        answer, method = compose(q, text, "yes")
        self.assertTrue(answer.startswith("No."))
        self.assertEqual(method, "eligibility rule")

    def test_reject_unqualified_stipend(self):
        for text in [
            "The stipend is up to INR 9000.",
            "The stipend is INR 9000 if selected.",
        ]:
            self.assertEqual(compose("stipend", text, "INR 9000")[0], text)
