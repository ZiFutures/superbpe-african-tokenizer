"""
src/superbpe/preprocessing/dedup.py  (Section 5.4 Deduplication with MinHash)

Fix (Dec 2026): the first version used 13-word shingles only. A document
shorter than 13 words produced an empty MinHash, and all empty MinHashes are
identical, so every short document after the first was dropped as a
"duplicate". Sentence-level sources (MasakhaNER, FLORES, OPUS) lost most of
their data. Now:
  - exact duplicates are caught with a hash set (cheap, works for any length)
  - documents with at least `n` words use word n-gram shingles
  - shorter documents use character 5-gram shingles
"""

import hashlib

from datasketch import MinHash, MinHashLSH

WORD_SHINGLE = 5
CHAR_SHINGLE = 5


def build_dedup_index(threshold: float = 0.85) -> MinHashLSH:
    return MinHashLSH(threshold=threshold, num_perm=128)


def _shingles(text: str, n: int = WORD_SHINGLE):
    words = text.lower().split()
    if len(words) >= n:
        return {' '.join(words[i:i + n]) for i in range(len(words) - n + 1)}
    joined = ' '.join(words)
    if len(joined) <= CHAR_SHINGLE:
        return {joined}
    return {joined[i:i + CHAR_SHINGLE] for i in range(len(joined) - CHAR_SHINGLE + 1)}


def document_minhash(text: str, n: int = WORD_SHINGLE) -> MinHash:
    m = MinHash(num_perm=128)
    for s in _shingles(text, n):
        m.update(s.encode('utf-8'))
    return m


def deduplicate_stream(documents, threshold: float = 0.85):
    lsh = build_dedup_index(threshold)
    exact = set()
    for doc in documents:
        key = hashlib.md5(' '.join(doc.text.lower().split()).encode('utf-8')).digest()
        if key in exact:
            continue
        exact.add(key)
        m = document_minhash(doc.text)
        if lsh.query(m):  # near-duplicate found
            continue
        lsh.insert(doc.id, m)
        yield doc
