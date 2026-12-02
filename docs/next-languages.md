# Next languages (version 2)

Checked 2 December 2026. Sizes are what the sources hold, before cleaning. For comparison, Setswana (our thinnest good language) ended up with about 40 million characters and Wolof with about 20 million.

## Ready: plenty of text

| Language | Code | FineWeb-2 | Other sources |
|---|---|---|---|
| Malagasy | mg | `plt_Latn`, 273k docs (384 MB) | Wikipedia 96k articles, OPUS-100 591k sentences, CC-100 |
| Shona | sn | `sna_Latn`, 84k docs (150 MB) | Wikipedia 12k |
| Tigrinya | ti | `tir_Ethi`, 72k docs (131 MB) | Wikipedia small. Ethiopic script, shares pieces with Amharic |
| Oromo | om | `gaz_Latn`, 48k docs (58 MB) | CC-100, Wikipedia 2k |
| Kirundi | rn | `run_Latn`, 75k docs (68 MB) | Close to Kinyarwanda |
| Luganda | lg | `lug_Latn`, 36k docs (38 MB) | CC-100, Wikipedia 4k |
| Lingala | ln | `lin_Latn`, 21k docs (27 MB) | CC-100, Wikipedia 4k |

## Usable: thin, about like Setswana

| Language | Code | FineWeb-2 | Other sources |
|---|---|---|---|
| Twi (Akan) | tw | `twi_Latn`, 6k docs (15 MB) | Wikipedia 4k |
| Ewe | ee | `ewe_Latn`, 7k docs (16 MB) | Wikipedia 1k |
| Sepedi | nso | `nso_Latn`, 6k docs (12 MB) | CC-100 (`ns`), Wikipedia 9k |
| Xitsonga | ts | `tso_Latn`, 7k docs (13 MB) | Wikipedia 1k |

## Too thin for now: need another source first

| Language | Code | What there is |
|---|---|---|
| Fula/Fulfulde | ff | Split across dialects: `fuv_Latn` 1 MB, `fuf_Latn` 2 MB, CC-100 small, Wikipedia 2k |
| Tshivenda | ve | FineWeb-2 6 MB |
| siSwati | ss | FineWeb-2 4 MB, CC-100 tiny |
| isiNdebele | nr | FineWeb-2 5 MB, no Wikipedia |
| Kikuyu | ki | FineWeb-2 2 MB |
| Bemba | bem | FineWeb-2 3 MB, no Wikipedia |
| Luo | luo | FineWeb-2 4 MB, no Wikipedia |

Fula is a big language (about 40 million speakers), so it is worth finding more text for. Not yet checked: MADLAD-400, and for the South African languages, the government NCHLT corpora.

## Plan

- Version 2 = the 14 we have + the 7 ready + the 4 usable = 25 languages.
- Vocabulary 80,000 to 100,000 (was 50,000 for 14).
- Compare every old language against the 14-language results, to check none got worse.
- To add a language: `configs/languages.yaml`, the code maps in `src/superbpe/data/loaders.py` (CC-100, FineWeb-2, Wikipedia, OPUS), and `LANGS` in `scripts/run_full.py`.
