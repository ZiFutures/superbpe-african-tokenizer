# Technical document: SuperBPE for African languages

ZiFutures, version 0.2 (December 2026). This replaces the earlier `Technical_Implementation_Document_v1.1.docx`, which is not in the repo. It describes what the code does now.

## 1. Goal

A tokenizer that splits African-language text into fewer, more meaningful pieces than tokenizers built mostly for English. Fewer tokens means cheaper and faster AI, more text fitting in a model's context, and usually better understanding.

**Languages (14):** Swahili, isiZulu, Yoruba, Igbo, Hausa, Amharic, Somali, Wolof, the South African languages isiXhosa, Sesotho, Setswana and Afrikaans, and Kinyarwanda (Rwanda) and Chichewa (Malawi), all added December 2026.

**Pilot (done, 1 Dec 2026):** Swahili and isiZulu, 20,000 tokens. On held-out text: 1.28 tokens per word for Swahili and 1.84 for isiZulu, against 1.87 and 2.71 for GPT-4o's tokenizer.

**Full run (done, 2 Dec 2026):** all 14 languages, 50,000 tokens, `scripts/run_full.py` on a laptop (or `notebooks/colab_full.ipynb`). Tokens per word on held-out text: fewer than GPT-4o's tokenizer in all 14 languages (for example Swahili 1.45 against 1.87, Chichewa 1.62 against 2.26, Amharic 1.90 against 8.95). Against a plain BPE of the same size, SuperBPE needs 2% (isiZulu) to 18% (Setswana) fewer tokens, and the same in Amharic, short of the targets in configs/eval.yaml. Fully tone-marked Yoruba splits into many small pieces, because most training text leaves tone marks out. Next languages: [next-languages.md](next-languages.md).

## 2. Pipeline

| Stage | Script | What it does | Output |
|---|---|---|---|
| 1 Download | `scripts/01_download_data.py` | Pulls text from open sources (below), one JSONL per language | `data/corpus/{lang}_corpus.jsonl` |
| 2 Preprocess | `scripts/02_preprocess.py` | Unicode clean-up, language check, length and quality filters, tonal spelling check (Yoruba, Igbo), deduplication, 85/5/10 split | `data/processed/{lang}/{train,val,test}.jsonl` |
| 3 BPE | `scripts/03_train_bpe.py` | Ordinary BPE, words split on spaces first | `outputs/tokenizers/bpe/` |
| 4 SuperBPE | `scripts/04_train_superbpe.py` | Adds "superwords" that may cross spaces | `outputs/tokenizers/superbpe/vocab.json` |
| 5 Evaluate | `scripts/05_evaluate.py --type fertility` | Token counts on held-out text vs baselines | `outputs/results/fertility.csv` |
| 6 Package | not built yet | Publish on Hugging Face with a model card | |

The Colab notebook `notebooks/colab_pilot.ipynb` runs stages 1 to 5 for the pilot.

## 3. Data and ethics

| Source | Used | Notes |
|---|---|---|
| CC-100 | Yes | Web text. Every language except Sesotho, Kinyarwanda and Chichewa. |
| FineWeb-2 (`HuggingFaceFW/fineweb-2`) | Yes | Cleaned web text, ODC-BY. All 14 languages; the main source for Sesotho, Kinyarwanda and Chichewa. |
| Wikipedia (`wikimedia/wikipedia`) | Yes | Encyclopedic text. Repeated template lines are removed (see below). |
| OPUS-100 | Yes | Translated sentences: Yoruba, Hausa, Igbo, isiZulu, Amharic, isiXhosa, Afrikaans, Kinyarwanda. |
| Vuk'uzenzele (`dsfsi/vukuzenzele-monolingual`) | Yes | South African government newspaper, CC-BY-4.0. Small but clean: isiZulu, isiXhosa, Sesotho, Setswana, Afrikaans. |
| MasakhaNER 2.0 | When it loads | Script-based dataset; newer `datasets` versions may refuse it. The pipeline logs and carries on. |
| OPUS-100, FLORES, AfriBERTa corpus | When they load | As above |
| JW300 | **No** | JW.org's terms forbid text and data mining. Masakhane asked for permission, was refused, and stopped using it. We follow that. |

Cleaning: NFC (NFD for Ethiopic), whitespace collapsed, wrong-language documents dropped where `langdetect` supports the language (Swahili, Somali; others are not checked rather than wrongly filtered), 50 to 50,000 characters, a simple quality score, exact and near-duplicate removal.

**Added after the pilot:**
- Lines repeated in 20 or more documents (page templates such as "Viungo vya nje" or the bot-written weather boxes on isiZulu Wikipedia) are removed before cleaning. In the pilot they had become "superwords".
- Language check reads the first 1,000 characters only (faster, same result). Afrikaans is now checked too.

**Fixed in 0.2:**
- Deduplication used 13-word shingles only, so every document under 13 words looked identical and all but one were dropped. It now uses an exact-match check, 5-word shingles, and character shingles for short texts.
- Igbo was checked against Yoruba letters. Each language now has its own letter set.

## 4. Tokenizer design

**Stage 3 (subwords).** Hugging Face `tokenizers` BPE. Text is split on spaces and each word starts with `▁` (Metaspace), so tokens never cross words. Languages are balanced: each contributes up to a cap (full run: 40 million characters), and a smaller language is repeated up to 3 times to get closer to it. (The pilot gave every language the smallest language's total, which would let Setswana or Wolof cap all the others.) Sizes: 16,000 tokens in the pilot, 40,000 in the full run.

**Stage 4 (superwords).** SuperBPE continues learning merges without the space rule, so common phrases become single tokens. To use the fast Rust trainer, each stage 3 token is written as one private-use Unicode character; a normal BPE trained on those strings learns merges of whole stage 3 tokens, across spaces too. New tokens are then turned back into text and filtered:
- at most `max_superword_words` words (params.yaml: 4)
- no ": " inside (`colon_space_guard`)
- no unknown characters, no duplicates
Sizes: 20,000 tokens in total for the pilot, 50,000 for the full run (params.yaml).

**Fair baseline.** The full run also trains a plain BPE at the full 50,000 tokens (`--out bpe_full`). SuperBPE is judged against that same-size BPE. In the pilot it was compared with the smaller 16,000-token BPE, which made the gain look different from what it is.

**Encoding.** The final vocabulary is applied with a shortest-path search (`src/superbpe/tokenizer/vocab_tokenizer.py`): it always finds the fewest tokens that spell the text. We learned this approach by studying the competition winner, Team Bangweulu, and use the same encoder for every vocabulary we compare.

## 5. Evaluation

Measured on each language's test split:
- **characters per token** and **bytes per token** (higher is better)
- **tokens per word**, "fertility" (lower is better)

Compared with: our own BPE (stage 3), Team Bangweulu's winning tokenizer (30+ languages, 20,000 tokens; downloaded for comparison only, not republished), and OpenAI's o200k tokenizer used by GPT-4o (the "language tax" of a big English-first model).

Targets (configs/eval.yaml), SuperBPE against our BPE: token count ratio below 0.80, bytes per token at least 1.3 times as high, fertility below 0.7 times.

## 6. What is not built yet

- Morpheme boundary evaluation: needs gold morpheme segmentations per language (`data/eval/{lang}_morphemes.txt`).
- Downstream evaluation (MasakhaNER, AfriSenti, FLORES chrF): needs a small model trained with each tokenizer.
- Language-family morphology modules (`tokenizer/morphology/`).
- Digit grouping (`digit_grouping` in params.yaml) is not applied yet.
- Packaging and upload (stage 6).
- More South African languages (isiNdebele, siSwati, Tshivenda, Xitsonga, Sepedi): add to `configs/languages.yaml` (the only list now) and to the loaders' code maps.

## 7. Credits

Code and design: Zione Kamtambe, ZiFutures. Comparison tokenizer and the shortest-path encoding idea: Team Bangweulu (Wiam Atfi, George Aladejana, mentor Elinah Moyo), github.com/AtfiWiam/C10-team-Bangweulu. Data: the open datasets listed above and their communities, especially Masakhane.
