"""
scripts/04_train_superbpe.py

Stage 4: SuperBPE, the "superword" stage.

Stage 3 learned subwords that never cross a space. Here we keep those and
learn extra tokens that may cross spaces ("superwords", e.g. " ya kwanza" or
" ngiyabonga kakhulu"), up to the total vocabulary size.

How (fast, using the same Rust trainer as stage 3):
  1. Encode the training text with the stage 3 tokenizer.
  2. Write each stage 3 token as one private-use Unicode character, so a
     sentence becomes a string of "letters" with no spaces in it.
  3. Train an ordinary BPE on those strings with no word splitting. Its merges
     are exactly merges of stage 3 tokens, across word boundaries too.
  4. Turn the new tokens back into text, drop the ones that break our rules
     (too many words, ": " inside, unknown characters), and keep the most
     frequent until the vocabulary is full.

Usage (pilot):
    python scripts/04_train_superbpe.py --langs sw zu --vocab-size 20000

Writes outputs/tokenizers/superbpe/vocab.json (flat vocabulary, encoded with
the shortest-path VocabTokenizer) and superwords_sample.txt.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml
from tokenizers import Tokenizer, models, trainers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')  # Windows consoles: print any language safely
from superbpe.tokenizer.corpus import balanced_texts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BPE_DIR = PROJECT_ROOT / 'outputs' / 'tokenizers' / 'bpe'
OUT_DIR = PROJECT_ROOT / 'outputs' / 'tokenizers' / 'superbpe'
PUA_BASE = 0xF0000          # Supplementary Private Use Area-A
PUA_SIZE = 0xFFFFD - 0xF0000
SENTENCE_END = re.compile(r'(?<=[.!?።፧])\s+')


def sentences(texts):
    for text in texts:
        for s in SENTENCE_END.split(text):
            if s.strip():
                yield s


def main():
    params = yaml.safe_load(open(PROJECT_ROOT / 'params.yaml', encoding='utf-8'))
    sb = params['superbpe']

    parser = argparse.ArgumentParser(description='Stage 4: train SuperBPE')
    parser.add_argument('--langs', nargs='+', default=['sw'])
    parser.add_argument('--vocab-size', type=int, default=params['tokenizer']['vocab_size'],
                        help='Final vocabulary size (default: tokenizer.vocab_size in params.yaml)')
    parser.add_argument('--max-chars-per-lang', type=int, default=None,
                        help='Training text per language for this stage (can be smaller than stage 3 to save memory)')
    parser.add_argument('--max-repeat', type=int, default=1)
    parser.add_argument('--batch', type=int, default=2000)
    args = parser.parse_args()

    stage1 = Tokenizer.from_file(str(BPE_DIR / 'tokenizer.json'))
    vocab1 = stage1.get_vocab()                      # token -> id
    id_to_tok = {i: t for t, i in vocab1.items()}
    special = set(params['tokenizer']['special_tokens'])
    unk_id = vocab1.get('<UNK>')
    t = len(vocab1)
    extra = args.vocab_size - t
    if extra <= 0:
        sys.exit(f'--vocab-size ({args.vocab_size}) must be bigger than the stage 3 vocabulary ({t}).')
    if t > PUA_SIZE:
        sys.exit(f'Stage 3 vocabulary too big for this method ({t} > {PUA_SIZE}).')
    print(f'Stage 3 vocabulary: {t:,} tokens. Learning up to {extra:,} more.')

    def mapped_stream():
        batch = []
        for s in sentences(balanced_texts(args.langs, 'train', args.max_chars_per_lang, args.max_repeat)):
            batch.append(s)
            if len(batch) >= args.batch:
                yield from _map(batch)
                batch = []
        if batch:
            yield from _map(batch)

    def _map(batch):
        for enc in stage1.encode_batch(batch, add_special_tokens=False):
            if len(enc.ids) > 1:
                yield ''.join(chr(PUA_BASE + i) for i in enc.ids)

    alphabet = [chr(PUA_BASE + i) for i in range(t)]
    # Ask for more than we need, because some new tokens will be filtered out.
    trainer = trainers.BpeTrainer(
        vocab_size=t + int(extra * 1.5),
        min_frequency=params['tokenizer']['min_frequency'],
        initial_alphabet=alphabet,
        special_tokens=[],
        show_progress=True,
    )
    stage2 = Tokenizer(models.BPE())  # no pre-tokenizer: merges may cross words
    stage2.train_from_iterator(mapped_stream(), trainer=trainer)

    def unmap(s):
        return ''.join(id_to_tok[ord(c) - PUA_BASE] for c in s)

    base = {tok.replace('▁', ' '): i for tok, i in vocab1.items() if tok not in special}
    added, skipped = [], {'too_many_words': 0, 'colon_space': 0, 'unknown': 0, 'duplicate': 0}
    for tok, _ in sorted(stage2.get_vocab().items(), key=lambda kv: kv[1]):
        if len(tok) < 2:
            continue  # single stage 3 token, already in the vocabulary
        if unk_id is not None and chr(PUA_BASE + unk_id) in tok:
            skipped['unknown'] += 1
            continue
        text = unmap(tok).replace('▁', ' ')
        if text.count(' ') > sb['max_superword_words']:
            skipped['too_many_words'] += 1
            continue
        if sb.get('colon_space_guard') and ': ' in text:
            skipped['colon_space'] += 1
            continue
        if text in base:
            skipped['duplicate'] += 1
            continue
        base[text] = t + len(added)
        added.append(text)
        if len(added) >= extra:
            break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'vocab.json').write_text(json.dumps({
        'name': f'SuperBPE ({"+".join(args.langs)})',
        'prepend_space': True,
        'markers': False,
        'stage1_size': t,
        'token_to_id': base,
    }, ensure_ascii=False), encoding='utf-8')

    multi = [a for a in added if a.strip().count(' ') >= 1]
    (OUT_DIR / 'superwords_sample.txt').write_text('\n'.join(repr(a) for a in multi[:300]), encoding='utf-8')
    print(f'Stage 4 done: {len(base):,} tokens ({len(added):,} new, of which {len(multi):,} cross a space).')
    print(f'Skipped: {skipped}')
    print('First superwords:', ', '.join(repr(a) for a in multi[:15]))
    if len(added) < extra:
        print(f'Note: only {len(added):,} of {extra:,} extra slots were filled. More training text would help.')


if __name__ == '__main__':
    main()
