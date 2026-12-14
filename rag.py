"""Single-notice question answering. Every citation comes from the PDF reader."""

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_BYTES = 5 * 1024 * 1024
MAX_PAGES = 80
MAX_CHARS = 250_000
MAX_QUESTION = 300
NOT_STATED = "Not stated in the retrieved text."
MODES = ("baseline", "neural")


@dataclass(frozen=True)
class Passage:
    page: int
    text: str


@dataclass(frozen=True)
class Notice:
    filename: str
    pages: int
    passages: tuple[Passage, ...]
    blank_pages: tuple[int, ...]


@dataclass(frozen=True)
class Answer:
    answer: str
    file: str
    page: int | None
    evidence: str
    method: str


def split_page(text: str):
    """Respect PDF pages. Join wrapped sentences and overlap long windows."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    blocks = []
    for line in lines:
        if re.fullmatch(r"(Page )?\d+\s*(of|/)\s*\d+", line, re.IGNORECASE):
            continue
        # Keep short headings separate, but attach labels and wrapped continuations.
        prev = blocks[-1] if blocks else ""
        if prev and (
            prev.endswith(":")
            or (
                prev[-1] not in ".!?"
                and (
                    line[0].islower()
                    or len(prev.split()) >= 8
                    or prev.endswith((",", " and", " are"))
                )
            )
        ):
            blocks[-1] += " " + line
        else:
            blocks.append(line)
    for block in blocks:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", block):
            words = sentence.split()
            for start in range(0, len(words), 65):
                yield " ".join(words[start : start + 85])
                if start + 85 >= len(words):
                    break


def read_notice(filename: str, raw: bytes) -> Notice:
    if len(raw) > MAX_BYTES:
        raise ValueError("Choose a PDF of 5 MB or less.")
    if not filename.lower().endswith(".pdf") or b"%PDF-" not in raw[:1024]:
        raise ValueError("Choose a valid PDF file.")
    try:
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted:
            raise ValueError("Please use a PDF without password protection.")
        pages = len(reader.pages)
        if pages > MAX_PAGES:
            raise ValueError(f"Choose a shorter notice of at most {MAX_PAGES} pages.")
        chunks, blank = [], []
        size = 0
        for page, obj in enumerate(reader.pages, start=1):
            text = obj.extract_text() or ""
            size += len(text)
            if size > MAX_CHARS:
                raise ValueError("Too much text. Split the PDF into smaller files.")
            if not text.strip():
                blank.append(page)
            chunks.extend(
                Passage(page, s) for s in split_page(text) if re.search(r"\w", s)
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read the PDF. Try exporting a new copy.") from exc
    if not chunks:
        raise ValueError("No selectable text found. Run OCR on scanned pages first.")
    return Notice(filename, pages, tuple(chunks), tuple(blank))


# Expand common Indian internship terminology before ranking in either mode.
ALIASES = {
    "deadline": r"last date(?: to apply)?|closing date|due date|apply by|applications close|when (?:do|will) applications close",
    "stipend": r"pay|paid|salary|payment|remuneration|compensation|allowance",
    "eligible": r"eligibility|qualify|qualified|who can apply",
    "final year": r"eighth semester|8th sem(?:ester)?|last year students|final semester",
    "duration": r"how long|how many months|how many weeks|lasts",
    "location": r"where|based in|located in",
    "housing": r"hostel|accommodation",
    "skill": r"skills|must know|proficient in",
    "cgpa": r"gpa|grade point average",
    "remote": r"work from home|wfh",
    "btech": r"b\.?\s?tech",
    "bsc": r"b\.?\s?sc",
    "mtech": r"m\.?\s?tech",
    "bca": r"b\.?\s?c\.?\s?a",
    "msc": r"m\.?\s?sc",
    "first year": r"1st year",
    "second year": r"2nd year",
    "third year": r"3rd year",
}


def normalize(text: str) -> str:
    text = re.sub(r"[-–—‐‑]", " ", text.lower())
    text = " ".join(text.split())
    for term, pattern in ALIASES.items():
        text = re.sub(rf"\b(?:{pattern})\b", term, text)
    return text


# Avoid answering a question about one field from a passage about another.
TOPICS = {
    "final year": r"final year|graduates only|completed (?:their |a )?degree",
    "stipend": r"stipend|unpaid|unremunerated",
    "deadline": r"deadline|no later than",
    "duration": r"duration|weeks?|months?|days?",
    "location": r"location|remote|on site|hybrid",
    "housing": r"housing",
    "skill": r"skill|experience in|knowledge of|proficiency",
    "cgpa": r"cgpa",
    "age": r"age|years old",
    "backlogs?": r"backlogs?|arrears",
    "fees?": r"fees?|charges?",
    "certificate": r"certificate|certification",
    "how (?:to|do i|can i) apply": r"send|portal|submit|email|online|visit|https?",
    "requirements?": r"eligible|skill|must|minimum|required|requirements?",
    "percentage": r"percentage|marks|percent",
    "start date": r"start date|starts on|commences",
    "remote": r"remote|on site|in person|hybrid",
    "interview": r"interview",
    "eligible": r"eligible|ineligible|can apply|may apply|cannot apply|graduates only",
}


def relevant(query: str, passage: str) -> bool:
    # Headings alone do not establish a fact.
    if len(passage.split()) < 2 or re.fullmatch(
        r"(?:eligible|programme|application|internship|requirements)( and dates| details| deadline)?[.:]?"
        r"|fictional notice / for testing only|sample document",
        passage,
    ):
        return False
    qualifiers = re.findall(
        r"\b(?:first year|second year|third year|btech|mtech|bsc|msc|mca|bca|mba|"
        r"ai|cse|ece|civil|mechanical|electrical|data science|female|male|international)\b",
        query,
    )
    if any(not re.search(rf"\b{term}\b", passage) for term in qualifiers):
        return False
    for topic, terms in TOPICS.items():
        if re.search(rf"\b(?:{topic})\b", query) and not re.search(
            rf"\b(?:{terms})\b", passage
        ):
            return False
    return True


class TfidfIndex:
    threshold = 0.12

    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", stop_words="english"
        )
        try:
            self.matrix = self.vectorizer.fit_transform(texts)
        except ValueError as exc:
            raise ValueError("The PDF has too little searchable text.") from exc

    def rank(self, query):
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        return ((scores[i], i) for i in np.argsort(-scores, kind="stable"))


@lru_cache(maxsize=1)
def load_models():
    """Only load the optional weights when neural mode is explicitly selected."""
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    base = os.getenv("RAG_MODEL_DIR")

    def source(name):
        return str(Path(base) / name) if base else name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(
        source("sentence-transformers/all-MiniLM-L6-v2"), device=device
    )
    t5 = source("google/flan-t5-small")
    tokenizer = AutoTokenizer.from_pretrained(t5)
    generator = AutoModelForSeq2SeqLM.from_pretrained(t5).to(device).eval()
    return encoder, tokenizer, generator


class NeuralIndex:
    threshold = 0.30

    def __init__(self, texts):
        import faiss

        self.encoder, self.tokenizer, self.model = load_models()
        vectors = self.embed(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def embed(self, texts):
        vectors = self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.ascontiguousarray(vectors, dtype="float32")

    def rank(self, query):
        scores, ids = self.index.search(self.embed([query]), self.index.ntotal)
        return zip(scores[0], ids[0])

    def generate(self, question, evidence):
        import torch

        prompt = f"Answer using only the context.\nContext: {evidence}\nQuestion: {question}\nAnswer:"
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        )
        with torch.inference_mode():
            output = self.model.generate(
                **inputs.to(self.model.device), max_new_tokens=64, do_sample=False
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def explicit_decision(query, evidence):
    """Only infer yes/no for a simple, explicit final-year eligibility rule."""
    if "final year" not in query or not re.search(r"\b(can|are|may|eligible)\b", query):
        return None
    if re.search(
        r"\b(not|except|only|unless|if|provided|but|without|with|must|minimum)\b", query
    ):
        return None
    text = normalize(evidence).strip(" .")
    match = re.fullmatch(
        r"final year (?:btech )?students (are eligible(?: to apply)?|may apply|can apply|"
        r"are not eligible(?: to apply)?|are ineligible|cannot apply|may not apply)",
        text,
    )
    if not match:
        return None
    return "No" if re.search(r"not|ineligible", match[1]) else "Yes"


def compose(query, evidence, prediction=None):
    """Validate polarity and spans. Keep the full evidence when the model omits details."""
    decision = explicit_decision(query, evidence)
    if decision:
        verified = prediction and prediction.lower().strip(" .!") == decision.lower()
        return (
            f"{decision}. {evidence}",
            "FLAN-T5 + rule" if verified else "eligibility rule",
        )
    if prediction:
        span = prediction.strip(" .")
        source = evidence.lower()
        numbers = re.findall(r"\d+", source)
        # Keep conditions, units, dates and negations intact.
        if (
            len(span) >= 2
            and re.search(rf"(?<!\w){re.escape(span.lower())}(?!\w)", source)
            and numbers == re.findall(r"\d+", span)
            and not re.search(
                r"\b(no|not|only|unless|except|must|if|up to|ineligible|cannot)\b",
                source,
            )
            and not re.search(r"\b(eligible|final year)\b", query)
            and (
                "deadline" not in query
                or len(span.split()) > 1
                or re.search(r"\d[./-]\d", span)
            )
            and (
                "stipend" not in query
                or re.search(r"₹|inr|rs\.?|unpaid", span, re.IGNORECASE)
            )
        ):
            return span, "FLAN-T5"
    return evidence, "source passage"


class Assistant:
    """Build one index per notice so no answer can cite another file."""

    def __init__(self, notice: Notice, mode: str = "baseline"):
        if mode not in MODES:
            raise ValueError("Choose baseline or neural mode.")
        self.notice = notice
        self.mode = mode
        self.texts = [normalize(p.text) for p in notice.passages]
        self.index = (NeuralIndex if mode == "neural" else TfidfIndex)(self.texts)

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question or len(question) > MAX_QUESTION:
            raise ValueError(f"Ask a question of 1 to {MAX_QUESTION} characters.")
        query = normalize(question)
        for score, idx in self.index.rank(query):
            if score < self.index.threshold:
                break
            if not relevant(query, self.texts[idx]):
                continue
            hit = self.notice.passages[int(idx)]
            prediction = (
                self.index.generate(question, hit.text)
                if self.mode == "neural"
                else None
            )
            answer, method = compose(query, hit.text, prediction)
            return Answer(answer, self.notice.filename, hit.page, hit.text, method)
        return Answer(NOT_STATED, self.notice.filename, None, "", "no match")
