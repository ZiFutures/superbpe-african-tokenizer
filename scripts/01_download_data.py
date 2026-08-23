"""
scripts/01_download_data.py

Stage 1 entry point. Defaults to Swahili only, since that's our pilot
language (best existing data + eval coverage — see project discussion).
Pass --langs to run others, e.g.: python 01_download_data.py --langs sw zu
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from superbpe.data.pipeline import build_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / 'data'


def main():
    parser = argparse.ArgumentParser(description='Stage 1: Corpus Construction')
    parser.add_argument(
        '--langs', nargs='+', default=['sw'],
        help='Language codes to build corpora for (default: sw, the pilot language)'
    )
    args = parser.parse_args()

    for lang in args.langs:
        output_path = DATA_ROOT / 'corpus' / f'{lang}_corpus.jsonl'
        print(f'--- Building corpus for {lang} ---')
        build_corpus(lang=lang, data_root=DATA_ROOT, output_path=output_path)


if __name__ == '__main__':
    main()
