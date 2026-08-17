import re
from typing import List

# Simple text chunker: split on paragraphs and ensure chunk size limit

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split(" ")
    chunks = []
    i = 0
    while i < len(words):
        j = min(i + chunk_size, len(words))
        chunk = " ".join(words[i:j])
        chunks.append(chunk)
        i = j - overlap
        if i <= 0:
            i = j
    return chunks
