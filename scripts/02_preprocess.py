"""
scripts/02_preprocess.py

Stage 2 entry point. Runs the 9-step order of operations from Section 5.1
of the technical document against the raw corpus built by Stage 1, and
writes data/processed/{lang}/{train,val,test}.jsonl.

Usage: python scripts/02_preprocess.py --lang sw
"""

import argparse
import json
import sys
import time
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles: print any language safely

from superbpe.data.schema import CorpusDocument
from superbpe.preprocessing.normalize import normalize_unicode, validate_tonal_diacritics
from superbpe.preprocessing.filter import passes_language_id_check, compute_quality_score, passes_quality_filter
from superbpe.preprocessing.dedup import deduplicate_stream
from superbpe.preprocessing.boilerplate import learn_repeated_lines, strip_repeated_lines
from superbpe.preprocessing.splitter import split_documents

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_raw_documents(path: Path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield CorpusDocument(**json.loads(line))


def preprocess(lang: str):
    params = yaml.safe_load(open(PROJECT_ROOT / 'params.yaml', encoding='utf-8'))
    lang_cfg = yaml.safe_load(open(PROJECT_ROOT / 'configs' / 'languages.yaml', encoding='utf-8'))['languages']
    if lang not in lang_cfg:
        raise ValueError(f"'{lang}' not found in configs/languages.yaml")

    raw_path = PROJECT_ROOT / 'data' / 'corpus' / f'{lang}_corpus.jsonl'
    counts = {'raw': 0, 'lang_id_failed': 0, 'length_failed': 0, 'diacritic_failed': 0,
              'quality_failed': 0, 'kept_before_dedup': 0, 'deduped_out': 0}

    # Step 0 (added Dec 2026): learn lines repeated across many documents
    # (templates, page furniture) so they can be removed before normalization.
    repeated = learn_repeated_lines(d.text for d in load_raw_documents(raw_path))
    removed_examples = []
    print(f'[{lang}] Repeated template lines found: {len(repeated):,}')

    # Progress: one line every 10,000 documents, so a long run never looks stuck.
    with open(raw_path, encoding='utf-8') as f:
        total = sum(1 for line in f if line.strip())
    start = time.time()
    print(f'[{lang}] Cleaning {total:,} documents...', flush=True)

    def cleaned_stream():
        for doc in load_raw_documents(raw_path):
            counts['raw'] += 1
            if counts['raw'] % 10_000 == 0:
                done = counts['raw']
                mins = (time.time() - start) / 60
                left = mins / done * (total - done)
                print(f'[{lang}] {done:,} of {total:,} ({done / total:.0%}), '
                      f'kept {counts["kept_before_dedup"]:,}, '
                      f'{mins:.1f} min so far, about {left:.0f} min left', flush=True)

            # Step 0: remove repeated template lines
            doc.text = strip_repeated_lines(doc.text, repeated, removed_examples)

            # Steps 1-2: Unicode + whitespace normalization
            doc.text = normalize_unicode(doc.text, doc.script)
            doc.char_count = len(doc.text)
            doc.word_count = len(doc.text.split())

            # Step 3: language identification check
            if not passes_language_id_check(doc.text, lang):
                counts['lang_id_failed'] += 1
                continue

            # Step 4: length filter
            if doc.char_count < 50 or doc.char_count > 50000:
                counts['length_failed'] += 1
                continue

            # Step 5: script-specific diacritic validation (Yoruba, Igbo only)
            if not validate_tonal_diacritics(doc.text, lang):
                counts['diacritic_failed'] += 1
                continue

            # Steps 6-7: quality scoring + filter
            doc.quality_score = compute_quality_score(doc.text, lang)
            if not passes_quality_filter(doc, lang_cfg[lang]):
                counts['quality_failed'] += 1
                continue

            counts['kept_before_dedup'] += 1
            yield doc

    # Step 8: MinHash deduplication (streamed, so memory stays bounded)
    deduped = list(deduplicate_stream(cleaned_stream()))
    counts['deduped_out'] = counts['kept_before_dedup'] - len(deduped)

    print(f'[{lang}] Cleaning done in {(time.time() - start) / 60:.1f} min. Writing files...', flush=True)

    # Step 9: train/val/test split
    corpus_cfg = params['corpus']
    train, val, test = split_documents(
        deduped,
        train_fraction=corpus_cfg['train_fraction'],
        val_fraction=corpus_cfg['val_fraction'],
        test_fraction=corpus_cfg['test_fraction'],
        shuffle_seed=corpus_cfg['shuffle_seed'],
    )

    out_dir = PROJECT_ROOT / 'data' / 'processed' / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_docs in [('train', train), ('val', val), ('test', test)]:
        with open(out_dir / f'{split_name}.jsonl', 'w', encoding='utf-8') as f:
            for doc in split_docs:
                f.write(doc.model_dump_json() + '\n')

    print(f"\n--- Stage 2 report: {lang} ---")
    print(f"  Raw documents:          {counts['raw']:,}")
    print(f"  Failed language ID:     {counts['lang_id_failed']:,}")
    print(f"  Failed length filter:   {counts['length_failed']:,}")
    print(f"  Failed diacritic check: {counts['diacritic_failed']:,}")
    print(f"  Failed quality filter:  {counts['quality_failed']:,}")
    print(f"  Removed as duplicates:  {counts['deduped_out']:,}")
    print(f"  Final clean documents:  {len(deduped):,}")
    if removed_examples:
        print("  Examples of removed template lines:")
        for line in removed_examples[:10]:
            print(f"    {line[:80]}")
    print(f"    train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    print(f"  Written to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description='Stage 2: Preprocessing Pipeline')
    parser.add_argument('--lang', default='sw', help='Language code to preprocess (default: sw)')
    args = parser.parse_args()
    preprocess(args.lang)


if __name__ == '__main__':
    main()
