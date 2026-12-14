"""Ask a single question about one PDF from a terminal."""

import argparse
from pathlib import Path

from rag import MAX_BYTES, MODES, Assistant, read_notice

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("question")
    parser.add_argument("--mode", choices=MODES, default="baseline")
    args = parser.parse_args()
    try:
        with args.pdf.open("rb") as data:
            notice = read_notice(args.pdf.name, data.read(MAX_BYTES + 1))
        if notice.blank_pages:
            print("No text extracted from pages", *notice.blank_pages)
        result = Assistant(notice, args.mode).ask(args.question)
    except ImportError:
        parser.error("For neural mode install requirements-neural.txt.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(result.answer)
    if result.page is not None:
        print(f"{result.file} | page {result.page} | {result.method}")
        print(result.evidence)
