"""Local web UI. Sample indexes are cached, uploaded documents are request-scoped."""

import argparse
from dataclasses import asdict
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag import MAX_BYTES, MAX_QUESTION, MODES, Assistant, read_notice

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "Lakeview": "Data Science",
    "Orchid": "Machine Learning",
    "Summit": "Software",
}
app = FastAPI(title="Internship Eligibility Assistant")
app.mount("/assets", StaticFiles(directory=ROOT / "static"), name="assets")
model_lock = Lock()


def has_models():
    return all(
        find_spec(m) is not None
        for m in (
            "faiss",
            "sentence_transformers",
            "torch",
            "transformers",
            "sentencepiece",
        )
    )


def sample_path(name):
    if name not in SAMPLES:
        raise HTTPException(404, "Choose a sample notice or upload a PDF.")
    return ROOT / "samples" / f"{name}.pdf"


@lru_cache(maxsize=len(SAMPLES))
def sample_notice(name):
    path = sample_path(name)
    return read_notice(path.name, path.read_bytes())


@lru_cache(maxsize=2 * len(SAMPLES))
def sample_assistant(name, mode):
    return Assistant(sample_notice(name), mode)


def uploaded_notice(upload):
    try:
        name = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        return read_notice(name, upload.file.read(MAX_BYTES + 1))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/notices")
def notices():
    return {
        "neural": has_models(),
        "samples": [
            {"name": name, "role": role, "pages": sample_notice(name).pages}
            for name, role in SAMPLES.items()
        ],
    }


@app.get("/samples/{name}")
def sample(name: str):
    return FileResponse(sample_path(name), media_type="application/pdf")


@app.post("/api/inspect")
def inspect_pdf(pdf: Annotated[UploadFile, File()]):
    notice = uploaded_notice(pdf)
    return {"pages": notice.pages, "blank_pages": notice.blank_pages}


@app.post("/api/ask")
def ask(
    question: Annotated[str, Form(max_length=MAX_QUESTION)],
    mode: Annotated[str, Form()] = "baseline",
    sample: Annotated[str | None, Form()] = None,
    pdf: Annotated[UploadFile | None, File()] = None,
):
    if mode not in MODES or not question.strip():
        raise HTTPException(400, "Choose a valid mode and enter a question.")
    if bool(sample) == bool(pdf):
        raise HTTPException(400, "Choose exactly one notice.")
    if sample:
        sample_path(sample)
    notice = uploaded_notice(pdf) if pdf else None

    def run():
        engine = Assistant(notice, mode) if notice else sample_assistant(sample, mode)
        return asdict(engine.ask(question))

    if mode == "neural":
        if not has_models():
            raise HTTPException(
                503, "Install requirements-neural.txt and restart the app."
            )
        try:
            with model_lock:
                return run()
        except (ImportError, RuntimeError, OSError) as exc:
            raise HTTPException(
                503,
                "Could not load the neural models. Check the installation, "
                "internet connection or model cache, then try again.",
            ) from exc
    try:
        return run()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument(
        "--open", action="store_true", help="Open the app in your browser"
    )
    args = parser.parse_args()
    if args.open:
        import webbrowser
        from threading import Timer

        Timer(1.0, webbrowser.open, args=(f"http://127.0.0.1:{args.port}",)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
