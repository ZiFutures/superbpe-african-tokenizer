"""
scripts/03_train_bpe.py

Stage 3: train an ordinary BPE tokenizer (the "subword" stage).

Words are split on spaces first (Metaspace: every word starts with "▁"), so
tokens never cross a word boundary. This is both the baseline we compare
against and the starting point for SuperBPE in stage 4.

Usage (pilot):
    python scripts/03_train_bpe.py --langs sw zu --vocab-size 16000

Writes:
    outputs/tokenizers/bpe/tokenizer.json   Hugging Face format
    outputs/tokenizers/bpe/vocab.json       flat vocabulary for the demo page
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles: print any language safely
from superbpe.tokenizer.corpus import balanced_texts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOK_ROOT = PROJECT_ROOT / 'outputs' / 'tokenizers'


def export_flat_vocab(tokenizer: Tokenizer, path: Path, name: str, special_tokens):
    """Flat {token: id} with '▁' written as a normal space, for the browser demo
    and for VocabTokenizer."""
    vocab = tokenizer.get_vocab()
    flat = {t.replace('▁', ' '): i for t, i in vocab.items() if t not in special_tokens}
    path.write_text(json.dumps({
        'name': name,
        'prepend_space': True,
        'markers': False,
        'token_to_id': flat,
    }, ensure_ascii=False), encoding='utf-8')


def main():
    params = yaml.safe_load(open(PROJECT_ROOT / 'params.yaml', encoding='utf-8'))
    tok_cfg = params['tokenizer']

    parser = argparse.ArgumentParser(description='Stage 3: train BPE')
    parser.add_argument('--langs', nargs='+', default=['sw'])
    parser.add_argument('--vocab-size', type=int, default=params['superbpe']['transition_point'],
                        help='Stage 1 vocabulary size (default: superbpe.transition_point in params.yaml)')
    parser.add_argument('--max-chars-per-lang', type=int, default=None,
                        help='Cap the training text per language (default: smallest language total)')
    parser.add_argument('--max-repeat', type=int, default=1,
                        help='Repeat a small language up to this many times to get closer to the cap')
    parser.add_argument('--out', default='bpe',
                        help="Output folder under outputs/tokenizers (default 'bpe'; use 'bpe_full' for "
                             "the same-size baseline that SuperBPE is compared against)")
    args = parser.parse_args()
    OUT_DIR = TOK_ROOT / args.out

    special = tok_cfg['special_tokens']
    tokenizer = Tokenizer(models.BPE(unk_token='<UNK>'))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement='▁', prepend_scheme='always')
    tokenizer.decoder = decoders.Metaspace(replacement='▁', prepend_scheme='always')
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=tok_cfg['min_frequency'],
        special_tokens=special,
        limit_alphabet=1000,
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        balanced_texts(args.langs, 'train', args.max_chars_per_lang, args.max_repeat), trainer=trainer)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUT_DIR / 'tokenizer.json'))
    export_flat_vocab(tokenizer, OUT_DIR / 'vocab.json', f'BPE ({"+".join(args.langs)})', special)
    print(f'Stage 3 done: {tokenizer.get_vocab_size():,} tokens -> {OUT_DIR}')


if __name__ == '__main__':
    main()
