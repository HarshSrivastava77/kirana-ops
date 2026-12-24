from pathlib import Path

import pymupdf
import pytest

from kirana.ingest.pdf_text import NoTextLayerError, extract_text

PDF = Path(__file__).resolve().parents[1] / "data" / "invoices" / "INV-1001.pdf"


def test_generated_pdf_text() -> None:
    text = extract_text(PDF)
    assert "INV-1001" in text
    assert "726.12" in text


def test_pdf_page_limit(tmp_path: Path) -> None:
    path = tmp_path / "pages.pdf"
    with pymupdf.open() as document:
        for number in range(1, 5):
            page = document.new_page()
            page.insert_text((72, 72), f"Page {number}: " + "selectable text " * 5)
        document.save(path)
    text = extract_text(path)
    assert "Page 3:" in text
    assert "Page 4:" not in text
    assert "Page 2:" not in extract_text(path, max_pages=1)


@pytest.mark.parametrize("length", [0, 49, 50])
def test_text_layer_length_boundary(tmp_path: Path, length: int) -> None:
    path = tmp_path / "short.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        if length:
            page.insert_text((72, 72), "x" * length)
        document.save(path)
    if length < 50:
        with pytest.raises(NoTextLayerError, match="scanned images are v2"):
            extract_text(path)
    else:
        assert len(extract_text(path).strip()) == length


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_page_limit(limit: int) -> None:
    with pytest.raises(ValueError):
        extract_text(PDF, max_pages=limit)
