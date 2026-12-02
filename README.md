# SuperBPE for African Language Models

ZiFutures. A pipeline for training and evaluating SuperBPE tokenizers for fourteen African languages: Swahili, isiZulu, Yoruba, Igbo, Hausa, Amharic, Somali, Wolof, isiXhosa, Sesotho, Setswana, Afrikaans, Kinyarwanda and Chichewa.

Full description: [docs/TECHNICAL.md](docs/TECHNICAL.md).

## Quick start (Google Colab)

- `notebooks/colab_pilot.ipynb`: Swahili and isiZulu, 20,000 tokens, under an hour.
- `notebooks/colab_full.ipynb`: all 14 languages, 50,000 tokens, 3 to 6 hours. Saves progress to Google Drive, so it can be restarted.

Open one in Colab and choose Runtime > Run all.

## Full run on your own computer (VS Code)

No Colab disconnections. Needs about 16 GB of memory and a few hours.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-colab.txt
python scripts/run_full.py
```

It can be stopped and started again: finished languages and stages are skipped. The log is in `outputs/run_full_log.txt`. Data is read straight from Hugging Face's parquet files, so the `datasets` library (and pandas) is not needed.

## Local setup

```bash
conda env create -f environment.yml
conda activate superbpe
```

or the light install: `pip install -r requirements-colab.txt`

## Pipeline stages

| Step | Command | Status |
|---|---|---|
| 1 | `python scripts/01_download_data.py --langs sw zu [--sources ...] [--max-docs N]` | Built |
| 2 | `python scripts/02_preprocess.py --lang sw` | Built |
| 3 | `python scripts/03_train_bpe.py --langs sw zu --vocab-size 16000` | Built |
| 4 | `python scripts/04_train_superbpe.py --langs sw zu --vocab-size 20000` | Built |
| 5 | `python scripts/05_evaluate.py --type fertility --langs sw zu` | Fertility built; morpheme and downstream not yet |
| 6 | `python scripts/06_package_and_upload.py` | Not built yet |

## Credits

Comparison tokenizer and the shortest-path encoding idea: Team Bangweulu (Wiam Atfi, George Aladejana, mentor Elinah Moyo). JW300 is deliberately not used; see docs/TECHNICAL.md.
