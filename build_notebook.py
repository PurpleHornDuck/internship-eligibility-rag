"""Regenerate the standalone notebook from the same code used by the app."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cells = []


def cell(kind, name, text):
    item = {
        "id": name,
        "cell_type": kind,
        "metadata": {},
        "source": text.strip().splitlines(True),
    }
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    cells.append(item)


def source(filename):
    return (
        (ROOT / filename)
        .read_text(encoding="utf-8")
        .split('if __name__ == "__main__":')[0]
    )


cell(
    "markdown",
    "intro",
    """
# Noticewise | Internship Eligibility Assistant
Ask a question about one internship PDF and inspect the supporting text and page number.

**Start here.** In a fresh Google Colab runtime choose **Runtime → Run all**. The default demo creates three fictional notices and runs on CPU. No repository checkout or API key is needed.

- Leave `NEURAL_RAG = False` for the TF-IDF baseline. To use MiniLM, FAISS and FLAN-T5, set it to `True` before running all cells. The first neural run downloads the models.
- Change the question in **section 5** and run just that cell again.
- To search your own files, set `UPLOAD_MY_PDFS = True`. Use only notices you have permission to upload. Colab sends uploads to its hosted runtime.
""",
)
cell(
    "markdown",
    "settings",
    """
## 1. Choose a mode
The setup cell only installs missing packages. Use a fresh session if you have modified the runtime's ML packages.
""",
)
cell(
    "code",
    "setup",
    """
NEURAL_RAG = False  # @param {type:"boolean"}
UPLOAD_MY_PDFS = False  # @param {type:"boolean"}

import importlib.util
import subprocess
import sys

packages = {"pypdf": "pypdf>=6.1,<7", "reportlab": "reportlab>=4.2,<5",
            "sklearn": "scikit-learn>=1.5,<2", "numpy": "numpy>=1.26"}
if NEURAL_RAG:
    packages.update({"torch": "torch>=2.6", "transformers": "transformers>=4.57.6,<6",
                     "faiss": "faiss-cpu>=1.13.2,<2", "sentencepiece": "sentencepiece",
                     "sentence_transformers": "sentence-transformers>=5.2,<7"})
missing = [package for name, package in packages.items() if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *missing])
    importlib.invalidate_caches()
MODE = "neural" if NEURAL_RAG else "baseline"
print("Selected mode", MODE)
""",
)
cell(
    "markdown",
    "how-pdf",
    """
## 2. Extract text with page numbers
Each passage belongs to a single page. Long passages are split into windows of 85 words with 20 words of overlap. Blank pages are reported because they may need OCR.
""",
)
core = source("rag.py")
pdf, retrieval = core.split("# Expand common", 1)
cell("code", "read-pdf", pdf)
cell(
    "markdown",
    "how-search",
    """
## 3. Retrieve evidence and answer
The baseline ranks words and bigrams with TF-IDF. Neural mode encodes passages with MiniLM and ranks their normalized embeddings with FAISS. The best passage that passes the topic and similarity checks is sent to FLAN-T5.

The assistant checks answers against the source, preserving explicit final-year restrictions and falling back to the passage when a generated answer omits numbers or changes a condition. An unsuccessful search produces no citation.
""",
)
retrieval, answering = retrieval.split("def explicit_decision", 1)
cell("code", "search", "# Expand common" + retrieval)
cell("code", "answer", "def explicit_decision" + answering)
cell(
    "markdown",
    "how-samples",
    """
## 4. Prepare notices
The next cell builds the three demo PDFs. In upload mode you can select more than one PDF, and each will get its own index.
""",
)
cell(
    "code",
    "fixtures",
    source("build_samples.py")
    .replace("from io import BytesIO\n", "")
    .replace("from pathlib import Path\n", ""),
)
cell(
    "code",
    "index",
    """
if UPLOAD_MY_PDFS:
    from google.colab import files
    documents = files.upload()
else:
    documents = {name + ".pdf": make_sample(name) for name in NOTICES}

assistants = {}
for filename, data in documents.items():
    try:
        notice = read_notice(filename, data)
    except ValueError as error:
        print(filename, error)
        continue
    assistants[filename] = Assistant(notice, MODE)
    print(filename, "•", notice.pages, "pages •", len(notice.passages), "passages")
    if notice.blank_pages:
        print("No text on pages", *notice.blank_pages)
if not assistants:
    raise ValueError("Please supply at least one PDF with selectable text.")
""",
)
cell(
    "markdown",
    "how-query",
    """
## 5. Ask a question
Edit `filename` to select one of the printed filenames, or leave it empty for the first document. Try **What is the application deadline?** and **What is the monthly stipend?**
""",
)
cell(
    "code",
    "query",
    """
filename = ""  # @param {type:"string"}
question = "Can final-year students apply?"  # @param {type:"string"}
selected = filename.strip() or next(iter(assistants))
if selected not in assistants:
    raise ValueError("Choose one of these files: " + ", ".join(assistants))

result = assistants[selected].ask(question)
print(result.answer)
if result.page is not None:
    print(f"{result.file} • page {result.page} • {result.method}")
    print("Evidence:", result.evidence)
""",
)
cell(
    "markdown",
    "how-eval",
    """
## 6. Reproduce the eight demo checks
Each check verifies the expected text, file, page and source membership. Two deliberately missing facts should produce no page or quotation. These checks measure a small synthetic example and do not establish real-world accuracy.
""",
)
checks = "CASES = " + source("evaluate.py").split("CASES = ", 1)[1]
cell(
    "code",
    "checks",
    checks
    + """
if UPLOAD_MY_PDFS:
    print("Set UPLOAD_MY_PDFS to False to run the sample checks.")
else:
    passed = evaluate(assistants)
""",
)
cell(
    "markdown",
    "limitations",
    """
**Before relying on an answer**, read the source page. A single passage can miss exceptions, cross-page conditions and details in tables. “Not stated” means no suitable evidence was retrieved. Try another wording and inspect the full notice.
""",
)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {"name": "python"},
    },
}
out = ROOT / "notebooks" / "Noticewise_RAG.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(
    json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
)
