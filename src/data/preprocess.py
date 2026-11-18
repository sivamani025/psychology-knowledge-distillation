
import json
import re
from pathlib import Path

import fitz  # PyMuPDF

SOURCE_ROOT = Path(r"D:\Psychology Corpus")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "psychology_corpus.jsonl"

def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def main():
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {SOURCE_ROOT}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(SOURCE_ROOT.rglob("*.pdf"))

    if not pdf_files:
        raise RuntimeError("No PDF files found.")

    total_pages = 0
    records = []

    for pdf_path in pdf_files:
        category = pdf_path.parent.name
        print(f"Extracting: {pdf_path.name}")

        try:
            with fitz.open(pdf_path) as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    text = clean_text(page.get_text("text"))
                    total_pages += 1

                    # Retain page-level provenance and flag
                    # pages requiring OCR or manual inspection.
                    records.append({
                        "source_file": pdf_path.name,
                        "source_category": category,
                        "source_path": str(pdf_path),
                        "page_number": page_number,
                        "text": text,
                        "needs_ocr_review": len(text) < 100,
                    })

        except Exception as exc:
            print(f"ERROR reading {pdf_path.name}: {exc}")

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    empty_pages = sum(not r["text"] for r in records)
    short_pages = sum(r["needs_ocr_review"] for r in records)

    print("\n--- Extraction summary ---")
    print(f"PDF files discovered: {len(pdf_files)}")
    print(f"Pages processed: {total_pages}")
    print(f"Pages with no text: {empty_pages}")
    print(f"Pages needing OCR review: {short_pages}")
    print(f"Output: {OUTPUT_FILE.resolve()}")

if __name__ == "__main__":
    main()
