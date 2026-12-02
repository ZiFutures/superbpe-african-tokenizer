"""
scripts/run_full.py

The full run (all 14 languages, 50,000 tokens) on your own computer, for
example from the VS Code terminal. It does the same as
notebooks/colab_full.ipynb, without Colab's disconnections.

It can be stopped and started again: languages that are already done are
skipped, and so are stages whose output already exists. Everything printed
also goes to outputs/run_full_log.txt.

    python scripts/run_full.py                  # everything
    python scripts/run_full.py --langs st tn    # stages 1-2 for some languages only
    python scripts/run_full.py --redo 3         # train stage 3 (and later) again
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

LANGS = 'sw zu yo ig ha am so wo xh st tn af rw ny'.split()
SOURCES = 'cc100 fineweb2 wikipedia opus vukuzenzele'.split()
MAX_DOCS = 150_000           # per source and language
STAGE1_VOCAB = 40_000        # stage 3 subwords
FINAL_VOCAB = 50_000         # stage 4 total with superwords
STAGE3_CHARS = 40_000_000    # training characters per language for stage 3
STAGE4_CHARS = 10_000_000    # per language for stage 4
MAX_REPEAT = 3               # small languages repeated up to 3 times
EVAL_CHARS = 1_000_000

LOG = ROOT / 'outputs' / 'run_full_log.txt'
TOK = ROOT / 'outputs' / 'tokenizers'


def say(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(*args):
    cmd = [PY, '-u', *map(str, args)]
    say('RUN ' + ' '.join(str(a) for a in args))
    start = time.time()
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace',
                          env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}) as p:
        with open(LOG, 'a', encoding='utf-8') as log:
            for line in p.stdout:
                print(line, end='', flush=True)
                log.write(line)
    if p.returncode != 0:
        say(f'FAILED (exit {p.returncode}). Fix the error above, then run this script again; '
            'finished work is kept.')
        sys.exit(p.returncode)
    say(f'done in {(time.time() - start) / 60:.1f} min')


def has_data(lang):
    """A language is done only if its cleaned files exist and are not empty
    (a dropped internet connection can leave empty files behind)."""
    folder = ROOT / 'data' / 'processed' / lang
    return all((folder / f'{split}.jsonl').exists() and (folder / f'{split}.jsonl').stat().st_size > 0
               for split in ('train', 'test'))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--langs', nargs='+', default=None,
                    help='Only run stages 1-2 for these languages (then stop)')
    ap.add_argument('--redo', type=int, choices=[3, 4, 5], default=None,
                    help='Run this stage and the ones after it again, even if done')
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    say('=== ZiFutures SuperBPE full run ===')

    # Stages 1 and 2, one language at a time (the long part)
    for lang in (args.langs or LANGS):
        if has_data(lang):
            say(f'--- {lang}: already done, skipping ---')
            continue
        say(f'--- {lang}: download and clean ---')
        run('scripts/01_download_data.py', '--langs', lang, '--sources', *SOURCES, '--max-docs', MAX_DOCS)
        run('scripts/02_preprocess.py', '--lang', lang)
        if not has_data(lang):
            say(f'!!! {lang}: 0 documents. Probably the internet dropped. '
                'Run this script again later and it will try this language again.')
    if args.langs:
        say('Stopping after stages 1-2 because --langs was given.')
        return

    empty = [lang for lang in LANGS if not has_data(lang)]
    if empty:
        say(f'Not training yet: no data for {" ".join(empty)}. Check the internet '
            'connection and run this script again; only these languages will be downloaded.')
        sys.exit(1)

    redo = args.redo or 99

    # Stage 3: BPE at 40,000 (start of SuperBPE) and 50,000 (fair same-size baseline)
    common = ['--langs', *LANGS, '--max-chars-per-lang', STAGE3_CHARS, '--max-repeat', MAX_REPEAT]
    if redo <= 3 or not (TOK / 'bpe' / 'tokenizer.json').exists():
        run('scripts/03_train_bpe.py', '--vocab-size', STAGE1_VOCAB, *common)
    else:
        say('Stage 3 BPE: already done')
    if redo <= 3 or not (TOK / 'bpe_full' / 'tokenizer.json').exists():
        run('scripts/03_train_bpe.py', '--vocab-size', FINAL_VOCAB, *common, '--out', 'bpe_full')
    else:
        say('Stage 3 same-size BPE: already done')

    # Stage 4: SuperBPE
    if redo <= 4 or not (TOK / 'superbpe' / 'vocab.json').exists():
        run('scripts/04_train_superbpe.py', '--langs', *LANGS, '--vocab-size', FINAL_VOCAB,
            '--max-chars-per-lang', STAGE4_CHARS, '--max-repeat', MAX_REPEAT)
    else:
        say('Stage 4 SuperBPE: already done')

    # Stage 5: evaluate
    run('scripts/05_evaluate.py', '--type', 'fertility', '--langs', *LANGS, '--max-chars', EVAL_CHARS)

    say('Finished. Tokenizer: outputs/tokenizers/superbpe/vocab.json  '
        'Results: outputs/results/fertility.csv  '
        'Superword sample: outputs/tokenizers/superbpe/superwords_sample.txt')


if __name__ == '__main__':
    main()
