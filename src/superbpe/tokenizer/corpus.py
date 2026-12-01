"""
src/superbpe/tokenizer/corpus.py

Read the cleaned splits written by stage 2 (data/processed/{lang}/{split}.jsonl)
and balance the languages, so the language with the most data does not take
over the vocabulary.

Balance rule (Dec 2026, replaces "everyone gets the smallest language's total",
which let the smallest language cap all the others):
  - every language contributes up to `max_chars_per_lang` characters
  - a smaller language is repeated, up to `max_repeat` times, to get closer
    to that cap (the competition winners did the same with two passes)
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


def char_targets(langs, split='train', max_chars_per_lang=None, max_repeat=1):
    """Characters each language will contribute, and each language's total.
    Without a cap, the cap is the smallest language's total (pilot behaviour)."""
    totals = {lang: sum(len(t) for t in _texts(lang, split)) for lang in langs}
    cap = max_chars_per_lang or min(totals.values())
    targets = {lang: min(cap, total * max_repeat) for lang, total in totals.items()}
    return targets, totals


def balanced_texts(langs, split='train', max_chars_per_lang=None, max_repeat=1, report=True):
    """Yield texts language by language, each up to its target (see above)."""
    targets, totals = char_targets(langs, split, max_chars_per_lang, max_repeat)
    if report:
        print('Characters per language (available -> used):')
        for lang in langs:
            times = targets[lang] / totals[lang] if totals[lang] else 0
            print(f'  {lang}: {totals[lang]:>13,} -> {targets[lang]:>13,}  ({times:.1f}x)')
    for lang in langs:
        used = 0
        while used < targets[lang] and totals[lang]:
            for text in _texts(lang, split):
                if used >= targets[lang]:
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
