"""
src/superbpe/preprocessing/dedup.py  (Section 5.4 Deduplication with MinHash)
"""

from datasketch import MinHash, MinHashLSH


def build_dedup_index(threshold: float = 0.85) -> MinHashLSH:
    return MinHashLSH(threshold=threshold, num_perm=128)


def document_minhash(text: str, n: int = 13) -> MinHash:
    m = MinHash(num_perm=128)
    words = text.lower().split()
    for i in range(len(words) - n + 1):
        ngram = ' '.join(words[i:i + n])
        m.update(ngram.encode('utf-8'))
    return m


def deduplicate_stream(documents, threshold: float = 0.85):
    lsh = build_dedup_index(threshold)
    seen_ids = set()
    for doc in documents:
        m = document_minhash(doc.text)
        results = lsh.query(m)
        if results:  # near-duplicate found
            continue
        lsh.insert(doc.id, m)
        seen_ids.add(doc.id)
        yield doc
