"""
scripts/05_evaluate.py

Stage 5: evaluation.

--type fertility (built): on each language's held-out test split, count how
many tokens each tokenizer needs. Compared:
  - BPE (ours, stage 3), applied with its own merge rules
  - SuperBPE (ours, stage 4)
  - Team Bangweulu's competition-winning tokenizer (credited, downloaded
    from their public repo; trained on other data and 30+ languages)
  - OpenAI's o200k tokenizer (used by GPT-4o), if tiktoken is installed:
    shows the "language tax" a big English-first AI model charges

Metrics: characters per token and bytes per token (higher is better),
tokens per word ("fertility", lower is better), and the targets in
configs/eval.yaml (SuperBPE vs BPE).

--type morpheme / downstream: not built yet (need gold morpheme data and
model training). See docs/TECHNICAL.md.

Usage: python scripts/05_evaluate.py --type fertility --langs sw zu
"""

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

import yaml
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles: print any language safely
from superbpe.tokenizer.corpus import test_texts
from superbpe.tokenizer.vocab_tokenizer import VocabTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = PROJECT_ROOT / 'outputs' / 'tokenizers'
RESULTS = PROJECT_ROOT / 'outputs' / 'results'
BANGWEULU_URL = ('https://raw.githubusercontent.com/AtfiWiam/C10-team-Bangweulu/'
                 'main/superbpe_tokenizer/tokenizer.json')
BANGWEULU_PATH = PROJECT_ROOT / 'outputs' / 'compare' / 'bangweulu_tokenizer.json'


def load_counters():
    """Return {name: function(text) -> token count}."""
    counters = {}
    bpe = Tokenizer.from_file(str(TOK_DIR / 'bpe' / 'tokenizer.json'))
    counters['BPE (ours)'] = lambda s: len(bpe.encode(s, add_special_tokens=False).ids)

    full_path = TOK_DIR / 'bpe_full' / 'tokenizer.json'
    if full_path.exists():  # same size as SuperBPE: the fair baseline
        bpe_full = Tokenizer.from_file(str(full_path))
        counters['BPE same size'] = lambda s: len(bpe_full.encode(s, add_special_tokens=False).ids)

    sb_path = TOK_DIR / 'superbpe' / 'vocab.json'
    if sb_path.exists():
        sb = VocabTokenizer.load(sb_path)
        counters['SuperBPE (ours)'] = sb.count
    else:
        print('No SuperBPE vocabulary yet (run stage 4). Skipping it.')

    try:
        if not BANGWEULU_PATH.exists():
            BANGWEULU_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(BANGWEULU_URL, BANGWEULU_PATH)
        bw = VocabTokenizer.load(BANGWEULU_PATH, name='Bangweulu')
        counters['Bangweulu (winner)'] = bw.count
    except Exception as e:
        print(f'Could not load the Bangweulu tokenizer: {e}')

    try:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        counters['GPT-4o (o200k)'] = lambda s: len(enc.encode(s))
    except Exception as e:
        print(f'tiktoken not available, skipping the GPT-4o comparison: {e}')
    return counters


def fertility(langs, max_chars):
    counters = load_counters()
    rows = []
    for lang in langs:
        texts = list(test_texts(lang, max_chars))
        chars = sum(len(t) for t in texts)
        nbytes = sum(len(t.encode('utf-8')) for t in texts)
        words = sum(len(t.split()) for t in texts)
        print(f'\n[{lang}] test text: {len(texts):,} documents, {chars:,} characters, {words:,} words')
        for name, count in counters.items():
            tokens = sum(count(t) for t in texts)
            row = {
                'lang': lang, 'tokenizer': name, 'tokens': tokens,
                'chars_per_token': round(chars / tokens, 3),
                'bytes_per_token': round(nbytes / tokens, 3),
                'tokens_per_word': round(tokens / words, 3),
            }
            rows.append(row)
            print(f"  {name:<20} {tokens:>10,} tokens  {row['chars_per_token']:>6} chars/token  "
                  f"{row['tokens_per_word']:>6} tokens/word")
    return rows


def check_targets(rows):
    cfg = yaml.safe_load(open(PROJECT_ROOT / 'configs' / 'eval.yaml', encoding='utf-8'))['evaluation']
    names = {r['tokenizer'] for r in rows}
    base_name = 'BPE same size' if 'BPE same size' in names else 'BPE (ours)'
    print(f'\nTargets from configs/eval.yaml (SuperBPE vs {base_name}):')
    if base_name == 'BPE (ours)':
        print('  Note: this BPE is smaller than SuperBPE. Train bpe_full for a fair comparison.')
    for lang in sorted({r['lang'] for r in rows}):
        by = {r['tokenizer']: r for r in rows if r['lang'] == lang}
        if 'SuperBPE (ours)' not in by:
            continue
        b, s = by[base_name], by['SuperBPE (ours)']
        ratio = s['tokens'] / b['tokens']
        bpt = s['bytes_per_token'] / b['bytes_per_token']
        fert = s['tokens_per_word'] / b['tokens_per_word']
        ok = lambda good: 'met' if good else 'not met'
        print(f'  [{lang}] token count ratio {ratio:.3f} (target < {cfg["token_count_ratio"]["threshold"]}): '
              f'{ok(ratio < cfg["token_count_ratio"]["threshold"])}')
        print(f'  [{lang}] bytes per token ratio {bpt:.3f} (target > {cfg["bytes_per_token"]["threshold"]}): '
              f'{ok(bpt > cfg["bytes_per_token"]["threshold"])}')
        print(f'  [{lang}] fertility ratio {fert:.3f} (target < {cfg["fertility"]["threshold"]}): '
              f'{ok(fert < cfg["fertility"]["threshold"])}')


def main():
    parser = argparse.ArgumentParser(description='Stage 5: evaluation')
    parser.add_argument('--type', choices=['fertility', 'morpheme', 'downstream'], default='fertility')
    parser.add_argument('--langs', nargs='+', default=['sw'])
    parser.add_argument('--max-chars', type=int, default=2_000_000,
                        help='Test characters per language (default 2,000,000)')
    args = parser.parse_args()

    if args.type != 'fertility':
        sys.exit(f'--type {args.type} is not built yet. See docs/TECHNICAL.md, "What is not built yet".')

    rows = fertility(args.langs, args.max_chars)
    check_targets(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / 'fertility.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    with open(RESULTS / 'fertility.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\nSaved {RESULTS / "fertility.csv"}')


if __name__ == '__main__':
    main()
