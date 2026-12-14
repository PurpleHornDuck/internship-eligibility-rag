"""Reproduce the eight checks from the original portfolio notebook."""

import argparse
from pathlib import Path

from rag import MODES, Assistant, read_notice

CASES = [
    ("Lakeview.pdf", "Can final-year students apply?", 2, "yes"),
    ("Orchid.pdf", "Are final-year students eligible?", 1, "no"),
    ("Summit.pdf", "Can final-year students apply?", None, "not stated"),
    ("Lakeview.pdf", "What is the stipend?", 1, "15,000"),
    ("Orchid.pdf", "What is the monthly stipend?", 2, "20,000"),
    ("Summit.pdf", "What is the application deadline?", 1, "2 february"),
    ("Lakeview.pdf", "What is the last date to apply?", 2, "15 january"),
    ("Orchid.pdf", "Is housing provided?", None, "not stated"),
]


def evaluate(assistants):
    results = []
    for filename, question, expected_page, expected_text in CASES:
        assistant = assistants[filename]
        got = assistant.ask(question)
        if expected_page is None:
            cited = not got.evidence
        else:
            cited = any(
                p.text == got.evidence and p.page == got.page
                for p in assistant.notice.passages
            )
        ok = (
            got.file == filename
            and got.page == expected_page
            and cited
            and expected_text in got.answer.lower()
        )
        results.append(ok)
        print(
            "PASS" if ok else "FAIL",
            filename,
            question,
            "->",
            got.answer,
            f"({got.method}, page {got.page or '-'})",
        )
    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="baseline")
    mode = parser.parse_args().mode
    samples = Path(__file__).parent / "samples"
    assistants = {
        p.name: Assistant(read_notice(p.name, p.read_bytes()), mode)
        for p in sorted(samples.glob("*.pdf"))
    }
    raise SystemExit(0 if evaluate(assistants) else 1)
