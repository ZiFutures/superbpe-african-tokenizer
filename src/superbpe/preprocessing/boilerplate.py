"""
src/superbpe/preprocessing/boilerplate.py  (added Dec 2026)

Remove lines that repeat across many documents: page furniture and templates
such as "Viungo vya nje" (external links) on Swahili Wikipedia or the
bot-written weather boxes on isiZulu Wikipedia. In the pilot these ended up
as "superwords", which wastes vocabulary on text nobody writes.

Two passes over a language's raw corpus:
  1. learn: count, per line, how many documents contain it (on a sample)
  2. strip: drop those lines from every document
This runs before Unicode/whitespace normalization, because normalization
joins lines and the line structure would be lost.
"""

import hashlib
from collections import Counter


def _key(line: str) -> bytes:
    return hashlib.blake2b(' '.join(line.split()).lower().encode('utf-8'), digest_size=8).digest()


def _lines(text: str, max_len: int):
    for line in text.split('\n'):
        s = line.strip()
        if s and len(s) <= max_len:
            yield s


def learn_repeated_lines(texts, min_docs: int = 20, sample_docs: int = 200_000, max_len: int = 300) -> set:
    """Return keys of lines that appear in at least `min_docs` documents."""
    counts = Counter()
    for i, text in enumerate(texts):
        if i >= sample_docs:
            break
        counts.update({_key(s) for s in _lines(text, max_len)})
    return {k for k, c in counts.items() if c >= min_docs}


def strip_repeated_lines(text: str, repeated: set, removed_examples: list = None, max_len: int = 300) -> str:
    """Drop repeated lines. Optionally record a few removed lines for the report."""
    if not repeated:
        return text
    kept = []
    for line in text.split('\n'):
        s = line.strip()
        if s and len(s) <= max_len and _key(s) in repeated:
            if removed_examples is not None and len(removed_examples) < 15 and s not in removed_examples:
                removed_examples.append(s)
            continue
        kept.append(line)
    return '\n'.join(kept)
