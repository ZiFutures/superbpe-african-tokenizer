"""
scripts/01_download_data.py

Stage 1 entry point. Defaults to Swahili only, since that's our pilot
language (best existing data + eval coverage — see project discussion).
Pass --langs to run others, e.g.: python 01_download_data.py --langs sw zu

For a quick pilot run (Colab), limit the sources and the size:
    python scripts/01_download_data.py --langs sw zu --sources cc100 wikipedia --max-docs 100000
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles: print any language safely
from superbpe.data.pipeline import build_corpus, LOADERS_BY_NAME

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / 'data'


def main():
    parser = argparse.ArgumentParser(description='Stage 1: Corpus Construction')
    parser.add_argument(
        '--langs', nargs='+', default=['sw'],
        help='Language codes to build corpora for (default: sw, the pilot language)'
    )
    parser.add_argument(
        '--sources', nargs='+', choices=sorted(LOADERS_BY_NAME), default=None,
        help='Only use these sources (default: all)'
    )
    parser.add_argument(
        '--max-docs', type=int, default=None,
        help='Stop each source after this many documents (default: no limit)'
    )
    args = parser.parse_args()

    for lang in args.langs:
        output_path = DATA_ROOT / 'corpus' / f'{lang}_corpus.jsonl'
        print(f'--- Building corpus for {lang} ---')
        build_corpus(lang=lang, data_root=DATA_ROOT, output_path=output_path,
                     sources=args.sources, max_docs_per_source=args.max_docs)


if __name__ == '__main__':
    main()
