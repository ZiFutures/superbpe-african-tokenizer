"""
src/superbpe/data/loaders.py

One loader class per data source (Section 4 of the technical implementation
document). Every loader implements download() + stream() against the
BaseLoader contract, and yields CorpusDocument objects (schema.py).

Note: _get_script() is called by every loader in the original spec but was
never defined there. It's implemented here on BaseLoader, reading the
script type from configs/languages.yaml so it stays in sync with Section 3.1.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator
import functools
import yaml

from .schema import CorpusDocument

CONFIG_ROOT = Path(__file__).resolve().parents[3] / 'configs'


@functools.lru_cache(maxsize=1)
def _load_language_config() -> dict:
    with open(CONFIG_ROOT / 'languages.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)['languages']


def hf_rows(repo: str, config: str, split: str, columns=None):
    """Read a Hugging Face dataset row by row without the `datasets` library.

    Hugging Face keeps a parquet copy of every public dataset on the
    `refs/convert/parquet` branch, laid out as {config}/{split}/0000.parquet.
    We read those files in small batches with pyarrow over HTTP, so nothing
    big is downloaded at once and pandas is never needed. (Some laptops,
    including the one this was built on, block pandas' compiled files.)
    Works the same on Colab and on a local machine.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    base = f'datasets/{repo}@refs%2Fconvert%2Fparquet/{config}'
    folders = [d for d in fs.ls(base, detail=False)
               if d.rsplit('/', 1)[-1] in (split, f'partial-{split}')]
    if not folders:
        raise FileNotFoundError(f'{repo} {config}: no {split} split')
    files = sorted(f for f in fs.ls(folders[0], detail=False) if f.endswith('.parquet'))
    for path in files:
        with fs.open(path, 'rb', block_size=8 * 1024 * 1024) as fh:
            pf = pq.ParquetFile(fh)
            for batch in pf.iter_batches(batch_size=1000, columns=columns):
                yield from batch.to_pylist()


class BaseLoader(ABC):
    def __init__(self, lang: str, data_root: Path, max_docs: int = None):
        self.lang = lang
        self.data_root = data_root
        self.max_docs = max_docs  # optional cap for pilot runs (see pipeline.py)
        self.source_name = self.__class__.__name__.replace('Loader', '').lower()

    @abstractmethod
    def download(self) -> None:
        """Download raw data to self.data_root / 'raw' / self.source_name."""

    @abstractmethod
    def stream(self) -> Iterator[CorpusDocument]:
        """Yield CorpusDocument objects from downloaded raw data."""

    def _make_doc_id(self, index: int) -> str:
        return f"{self.lang}_{self.source_name}_{index:08d}"

    def _get_script(self) -> str:
        """Look up this language's script type from configs/languages.yaml."""
        langs = _load_language_config()
        try:
            return langs[self.lang]['script']
        except KeyError:
            raise ValueError(f"Language '{self.lang}' not found in configs/languages.yaml")


# ---------------------------------------------------------------------------
# 4.3 CC-100 Loader (Primary Source)
# ---------------------------------------------------------------------------
class CC100Loader(BaseLoader):
    BASE_URL = "http://data.statmt.org/cc-100/{lang}.txt.xz"

    def download(self) -> None:
        import requests, lzma
        url = self.BASE_URL.format(lang=self.lang)
        dest = self.data_root / 'raw' / 'cc100' / f'{self.lang}.txt'
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return  # skip if already downloaded
        # For pilot runs, stop early instead of unpacking the whole file
        # (Swahili alone is over 1 GB unpacked). CC-100 documents are a few
        # lines each, so 40 lines per wanted document is a safe margin.
        max_lines = self.max_docs * 40 if self.max_docs else None
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        tmp = dest.with_suffix('.part')
        with lzma.open(resp.raw) as xz, open(tmp, 'wb') as out:
            for n, line in enumerate(xz, 1):
                out.write(line)
                if max_lines and n >= max_lines:
                    break
        tmp.replace(dest)

    def stream(self) -> Iterator[CorpusDocument]:
        src = self.data_root / 'raw' / 'cc100' / f'{self.lang}.txt'
        with open(src, encoding='utf-8') as f:
            buffer = []
            idx = 0
            for line in f:
                line = line.strip()
                if line:
                    buffer.append(line)
                else:
                    if buffer:
                        text = ' '.join(buffer)
                        yield CorpusDocument(
                            id=self._make_doc_id(idx),
                            language=self.lang,
                            source='cc100',
                            text=text,
                            char_count=len(text),
                            word_count=len(text.split()),
                            script=self._get_script()
                        )
                        buffer = []
                        idx += 1


# ---------------------------------------------------------------------------
# 4.4 Masakhane Loader (NLP Community Datasets)
# ---------------------------------------------------------------------------
class MasakhaneLoader(BaseLoader):
    DATASET_MAP = {
        'sw': 'masakhane/masakhaner2',
        'yo': 'masakhane/masakhaner2',
        'ig': 'masakhane/masakhaner2',
        'ha': 'masakhane/masakhaner2',
        'zu': 'masakhane/masakhaner2',
    }

    def download(self) -> None:
        pass  # HuggingFace datasets handles caching automatically

    def stream(self) -> Iterator[CorpusDocument]:
        from datasets import load_dataset
        dataset_name = self.DATASET_MAP.get(self.lang)
        if dataset_name is None:
            return  # no Masakhane data for this language
        # Requires datasets<3.0 (see environment.yml) — masakhaner2 is still
        # a script-based dataset; newer `datasets` versions refuse to load it.
        dataset = load_dataset(dataset_name, self.lang, split='train', trust_remote_code=True)
        idx = 0
        for example in dataset:
            tokens = example.get('tokens', [])
            if not tokens:
                continue
            text = ' '.join(tokens)
            yield CorpusDocument(
                id=self._make_doc_id(idx),
                language=self.lang,
                source='masakhane',
                text=text,
                char_count=len(text),
                word_count=len(tokens),
                script=self._get_script()
            )
            idx += 1


# ---------------------------------------------------------------------------
# 4.5 Wikipedia Loader
# ---------------------------------------------------------------------------
class WikipediaLoader(BaseLoader):
    # NOTE: the original 'wikipedia' loading-script dataset is no longer
    # loadable — HuggingFace `datasets` (v3+) removed support for script-based
    # datasets entirely, so `trust_remote_code=True` now raises instead of
    # working. `wikimedia/wikipedia` is the maintained, parquet-based
    # replacement dump with an identical config naming scheme.
    WIKI_LANG_MAP = {
        'sw': 'sw', 'yo': 'yo', 'ig': 'ig', 'ha': 'ha',
        'am': 'am', 'so': 'so', 'zu': 'zu', 'wo': 'wo',
        'xh': 'xh', 'st': 'st', 'tn': 'tn', 'af': 'af',
        'rw': 'rw', 'ny': 'ny',
    }

    def download(self) -> None:
        pass  # read straight from Hugging Face (hf_rows)

    def stream(self) -> Iterator[CorpusDocument]:
        wiki_lang = self.WIKI_LANG_MAP[self.lang]
        dataset = hf_rows('wikimedia/wikipedia', f'20231101.{wiki_lang}', 'train', ['text'])
        for idx, example in enumerate(dataset):
            text = example['text'].strip()
            if len(text) < 100:
                continue  # skip stubs
            yield CorpusDocument(
                id=self._make_doc_id(idx),
                language=self.lang,
                source='wikipedia',
                text=text,
                char_count=len(text),
                word_count=len(text.split()),
                script=self._get_script()
            )


# ---------------------------------------------------------------------------
# 4.6 Additional Source Loaders: OPUS, FLORES, JW300, AfroLM
# ---------------------------------------------------------------------------
class OPUSLoader(BaseLoader):
    # NOTE: OPUS-100 pair names are alphabetically ordered, not always
    # 'en-xx' — e.g. Amharic is 'am-en' because 'am' < 'en'. Swahili, Somali,
    # and Wolof have no pair in OPUS-100 at all; those languages are simply
    # skipped by this loader (other sources cover them).
    OPUS_PAIR_MAP = {
        'yo': 'en-yo', 'ha': 'en-ha', 'ig': 'en-ig',
        'zu': 'en-zu', 'am': 'am-en',
        'xh': 'en-xh', 'af': 'af-en',   # no Sesotho or Setswana pair in OPUS-100
        'rw': 'en-rw',                  # no Chichewa pair
    }

    def download(self) -> None:
        pass

    def stream(self) -> Iterator[CorpusDocument]:
        pair = self.OPUS_PAIR_MAP.get(self.lang)
        if pair is None:
            return
        dataset = hf_rows('Helsinki-NLP/opus-100', pair, 'train', ['translation'])
        idx = 0
        for example in dataset:
            text = example['translation'].get(self.lang, '').strip()
            if len(text) < 10:
                continue
            yield CorpusDocument(
                id=self._make_doc_id(idx),
                language=self.lang,
                source='opus',
                text=text,
                char_count=len(text),
                word_count=len(text.split()),
                script=self._get_script()
            )
            idx += 1


class FLORESLoader(BaseLoader):
    FLORES_CODE_MAP = {
        'sw': 'swh_Latn', 'zu': 'zul_Latn', 'yo': 'yor_Latn', 'ig': 'ibo_Latn',
        'ha': 'hau_Latn', 'am': 'amh_Ethi', 'so': 'som_Latn', 'wo': 'wol_Latn',
        'xh': 'xho_Latn', 'st': 'sot_Latn', 'tn': 'tsn_Latn', 'af': 'afr_Latn',
        'rw': 'kin_Latn', 'ny': 'nya_Latn',
    }

    def download(self) -> None:
        pass

    def stream(self) -> Iterator[CorpusDocument]:
        from datasets import load_dataset
        flores_code = self.FLORES_CODE_MAP[self.lang]
        dataset = load_dataset('facebook/flores', flores_code, split='dev')
        for idx, example in enumerate(dataset):
            text = example['sentence'].strip()
            if not text:
                continue
            yield CorpusDocument(
                id=self._make_doc_id(idx),
                language=self.lang,
                source='flores',
                text=text,
                char_count=len(text),
                word_count=len(text.split()),
                script=self._get_script()
            )


class JW300Loader(BaseLoader):
    """
    DEPRECATED — retained for reference only, not used in the pipeline.

    In 2023 a legal review (CIPIT, Nairobi) found that Jehovah's Witnesses'
    copyright notice explicitly prohibits text/data mining of JW300 content.
    Masakhane requested permission to use it and were refused, and
    discontinued its use in their own pipeline as a result. This project
    follows that precedent: JW300Loader is excluded from LOADER_CLASSES in
    pipeline.py and should not be re-enabled without a genuine license.
    """
    def download(self) -> None:
        raise NotImplementedError('JW300 is excluded from this pipeline — see class docstring.')

    def stream(self) -> Iterator[CorpusDocument]:
        raise NotImplementedError('JW300 is excluded from this pipeline — see class docstring.')
        yield  # pragma: no cover


class AfroLMLoader(BaseLoader):
    def download(self) -> None:
        pass

    def stream(self) -> Iterator[CorpusDocument]:
        from datasets import load_dataset
        try:
            # Requires datasets<3.0 (see environment.yml) — script-based dataset.
            dataset = load_dataset('castorini/afriberta-corpus', self.lang, split='train', trust_remote_code=True)
        except Exception as e:
            print(f'AfroLM corpus not available for {self.lang}: {e}')
            return
        for idx, example in enumerate(dataset):
            text = example['text'].strip()
            if len(text) < 50:
                continue
            yield CorpusDocument(
                id=self._make_doc_id(idx),
                language=self.lang,
                source='afrolm',
                text=text,
                char_count=len(text),
                word_count=len(text.split()),
                script=self._get_script()
            )


# ---------------------------------------------------------------------------
# Added Dec 2026: FineWeb-2 and Vuk'uzenzele
# ---------------------------------------------------------------------------
class FineWeb2Loader(BaseLoader):
    """HuggingFaceFW/fineweb-2: cleaned web text for 1,000+ languages,
    ODC-BY licence, not gated. Covers all 14 of our languages, including
    Sesotho, Kinyarwanda and Chichewa, which CC-100 does not have. Streamed, so we only download what
    we use."""
    CODE_MAP = {
        'sw': 'swh_Latn', 'zu': 'zul_Latn', 'yo': 'yor_Latn', 'ig': 'ibo_Latn',
        'ha': 'hau_Latn', 'am': 'amh_Ethi', 'so': 'som_Latn', 'wo': 'wol_Latn',
        'xh': 'xho_Latn', 'st': 'sot_Latn', 'tn': 'tsn_Latn', 'af': 'afr_Latn',
        'rw': 'kin_Latn', 'ny': 'nya_Latn',
    }

    def download(self) -> None:
        pass  # streamed

    def stream(self) -> Iterator[CorpusDocument]:
        code = self.CODE_MAP.get(self.lang)
        if code is None:
            return
        dataset = hf_rows('HuggingFaceFW/fineweb-2', code, 'train', ['text'])
        for idx, example in enumerate(dataset):
            text = (example.get('text') or '').strip()
            if len(text) < 50:
                continue
            yield CorpusDocument(
                id=self._make_doc_id(idx),
                language=self.lang,
                source='fineweb2',
                text=text,
                char_count=len(text),
                word_count=len(text.split()),
                script=self._get_script()
            )


class VukuzenzeleLoader(BaseLoader):
    """dsfsi/vukuzenzele-monolingual: articles from the South African
    government newspaper Vuk'uzenzele in the official languages, CC-BY-4.0.
    Small (about 190 articles per language) but clean, local text."""
    CODE_MAP = {'zu': 'zul', 'xh': 'xho', 'st': 'sot', 'tn': 'tsn', 'af': 'afr'}

    def download(self) -> None:
        pass

    def stream(self) -> Iterator[CorpusDocument]:
        code = self.CODE_MAP.get(self.lang)
        if code is None:
            return
        idx = 0
        for split in ('train', 'eval', 'test'):
            dataset = hf_rows('dsfsi/vukuzenzele-monolingual', code, split, ['title', 'text'])
            for example in dataset:
                title = (example.get('title') or '').strip()
                text = (title + '\n' + (example.get('text') or '')).strip()
                if len(text) < 50:
                    continue
                yield CorpusDocument(
                    id=self._make_doc_id(idx),
                    language=self.lang,
                    source='vukuzenzele',
                    text=text,
                    char_count=len(text),
                    word_count=len(text.split()),
                    script=self._get_script()
                )
                idx += 1
