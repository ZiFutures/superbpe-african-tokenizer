"""
src/superbpe/preprocessing/splitter.py  (Step 9 of Section 5.1's order of
operations: train/val/test split). Listed in the repo structure (Section 1)
and referenced in the order-of-operations table, but no implementation was
given in the technical document — written here to match params.yaml exactly
(train_fraction / val_fraction / test_fraction / shuffle_seed).
"""

import random


def split_documents(documents: list, train_fraction: float, val_fraction: float,
                     test_fraction: float, shuffle_seed: int):
    """
    Split by document count (not token count), per the order-of-operations
    table. Returns (train, val, test) lists.
    """
    total = train_fraction + val_fraction + test_fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f'Split fractions must sum to 1.0, got {total}')

    docs = list(documents)
    rng = random.Random(shuffle_seed)
    rng.shuffle(docs)

    n = len(docs)
    n_train = int(n * train_fraction)
    n_val = int(n * val_fraction)
    # Remainder goes to test, so rounding never drops a document.
    train = docs[:n_train]
    val = docs[n_train:n_train + n_val]
    test = docs[n_train + n_val:]
    return train, val, test
