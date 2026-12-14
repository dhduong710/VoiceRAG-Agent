"""Create deterministic, original synthetic PDFs for M2; never use as course data."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New source directory")
    p.add_argument("--font", type=Path, required=True, help="Local TTF covering Vietnamese, e.g. Windows arial.ttf")
    a = p.parse_args()
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    root = Path(__file__).resolve().parents[1]
    fixture_path = root / "tests/fixtures/rag_m1/fixture.json"
    docs = json.loads(fixture_path.read_text(encoding="utf-8"))["documents"]
    pdfmetrics.registerFont(TTFont("PilotVietnamese", str(a.font)))
    a.out.mkdir(parents=True, exist_ok=False)
    registry = []
    for i, doc in enumerate(docs):
        name = f"synthetic_{i + 1}.pdf"
        path = a.out / name
        canvas = Canvas(str(path), pagesize=A4, invariant=1, pageCompression=1)
        canvas.setTitle("SYNTHETIC TV3 M2 - " + doc["title"])
        for page in range(1, 4):
            if i == 2 and page == 3:
                # Deliberately no text layer: exercise the review/OCR queue.
                canvas.setFillColorRGB(0.8, 0.9, 1)
                canvas.rect(80, 300, 400, 180, fill=1)
                canvas.showPage()
                continue
            canvas.setFont("PilotVietnamese", 10)
            canvas.drawString(48, 810, "VoiceRAG synthetic pilot")
            canvas.drawString(48, 32, "SYNTHETIC ONLY")
            canvas.setFont("PilotVietnamese", 13)
            canvas.drawString(48, 775, doc["title"])
            canvas.setFont("PilotVietnamese", 10)
            canvas.drawString(48, 755, f"Slide minh họa {90 + page}; không phải số trang PDF")
            base = doc["pages"][min(page - 1, len(doc["pages"]) - 1)]["text"]
            paragraphs = [base] * (8 if page == 1 else 2)
            if page == 2:
                paragraphs += ["Ví dụ công thức được giữ nguyên: x = a + b; alpha = 0.1.",
                               "Thông số | Giá trị | Ý nghĩa", "alpha | 0.1 | learning rate"]
            y = 725
            for paragraph in paragraphs:
                for line in simpleSplit(paragraph, "PilotVietnamese", 11, 495):
                    if y < 65:
                        raise ValueError("Synthetic source content does not fit page")
                    canvas.setFont("PilotVietnamese", 11)
                    canvas.drawString(48, y, line)
                    y -= 14
                y -= 10
            canvas.showPage()
        canvas.save()
        registry.append(dict(source_id=f"m2_synthetic_{i + 1}", relative_path=name,
                             title=doc["title"], document_version="synthetic_pdf_v1",
                             permission="synthetic_authored", status="approved",
                             source_hash=sha256(path.read_bytes()).hexdigest()))
    with (a.out / "source_registry.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(registry[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(registry)
    provenance = {"scope": "original synthetic pilot, not lecture corpus", "pages": 9,
                  "fixture_sha256": sha256(fixture_path.read_bytes()).hexdigest(),
                  "font_sha256": sha256(a.font.read_bytes()).hexdigest(), "sources": registry}
    (a.out / "generation_manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SYNTHETIC | 3 PDFs, 9 physical pages | {a.out}")


if __name__ == "__main__":
    main()
