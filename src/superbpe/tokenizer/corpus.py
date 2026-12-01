"""
src/superbpe/tokenizer/corpus.py

Read the cleaned splits written by stage 2 (data/processed/{lang}/{split}.jsonl)
and give every language the same amount of text, so the language with the
most data does not take over the vocabulary.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED = PROJECT_ROOT / 'data' / 'processed'


def _texts(lang: str, split: str):
    path = PROCESSED / lang / f'{split}.jsonl'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Run stage 2 for {lang} first.')
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)['text']


def char_budget(langs, split='train', max_chars_per_lang=None):
    """Characters each language may contribute: the smallest language's total,
    capped by max_chars_per_lang."""
    totals = {lang: sum(len(t) for t in _texts(lang, split)) for lang in langs}
    budget = min(totals.values())
    if max_chars_per_lang:
        budget = min(budget, max_chars_per_lang)
    return budget, totals


def balanced_texts(langs, split='train', max_chars_per_lang=None, report=True):
    """Yield texts language by language, each language up to the same budget."""
    budget, totals = char_budget(langs, split, max_chars_per_lang)
    if report:
        print(f'Characters available: ' + ', '.join(f'{l}={n:,}' for l, n in totals.items()))
        print(f'Using up to {budget:,} characters per language')
    for lang in langs:
        used = 0
        for text in _texts(lang, split):
            if used >= budget:
                break
            yield text
            used += len(text)


def test_texts(lang, max_chars=None):
    """Held-out test split for one language, optionally capped."""
    used = 0
    for text in _texts(lang, 'test'):
        if max_chars and used >= max_chars:
            break
        yield text
        used += len(text)
