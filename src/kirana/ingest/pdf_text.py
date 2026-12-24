from pathlib import Path

import pymupdf


class NoTextLayerError(ValueError):
    pass


def extract_text(path: Path, max_pages: int = 3) -> str:
    if max_pages < 1:
        raise ValueError("Page limit must be positive")
    with pymupdf.open(path) as document:
        text = "\n".join(
            document[index].get_text() for index in range(min(max_pages, len(document)))
        )
    if len(text.strip()) < 50:
        raise NoTextLayerError("No usable text layer; scanned images are v2")
    return text
