"""
src/superbpe/data/pipeline.py  (Section 4.7 Pipeline Orchestrator)
"""

from pathlib import Path

from .loaders import CC100Loader, MasakhaneLoader, WikipediaLoader
from .loaders import OPUSLoader, FLORESLoader, AfroLMLoader
from .loaders import FineWeb2Loader, VukuzenzeleLoader
# JW300Loader intentionally excluded — see its docstring in loaders.py
# (copyright: JW.org prohibits text/data mining; Masakhane discontinued its
# use for the same reason).

LOADER_CLASSES = [
    CC100Loader, FineWeb2Loader, WikipediaLoader, OPUSLoader,
    VukuzenzeleLoader, MasakhaneLoader, FLORESLoader, AfroLMLoader
]
LOADERS_BY_NAME = {cls.__name__.replace('Loader', '').lower(): cls for cls in LOADER_CLASSES}


def build_corpus(lang: str, data_root: Path, output_path: Path,
                 sources=None, max_docs_per_source=None):
    """Write one JSONL corpus for `lang`.

    sources: list of source names (cc100, masakhane, wikipedia, opus, flores,
        afrolm) to use; None means all.
    max_docs_per_source: stop each source after this many documents. Used
        for the Colab pilot so a run finishes in minutes, not hours.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classes = LOADER_CLASSES if not sources else [LOADERS_BY_NAME[s] for s in sources]
    total = 0
    with open(output_path, 'w', encoding='utf-8') as out:
        for LoaderClass in classes:
            loader = LoaderClass(lang=lang, data_root=data_root, max_docs=max_docs_per_source)
            written = 0
            print(f'[{lang}] {LoaderClass.__name__}: starting...', flush=True)
            try:
                loader.download()
                for doc in loader.stream():
                    out.write(doc.model_dump_json() + '\n')
                    written += 1
                    if written % 25_000 == 0:
                        print(f'[{lang}] {LoaderClass.__name__}: {written:,} so far', flush=True)
                    if max_docs_per_source and written >= max_docs_per_source:
                        break
            except Exception as e:
                # A single failing source should not take down the whole
                # corpus build — log and move on to the next loader.
                print(f'[{lang}] {LoaderClass.__name__} failed: {e}')
            print(f'[{lang}] {LoaderClass.__name__}: {written:,} documents')
            total += written
    print(f'[{lang}] Wrote {total:,} documents to {output_path}')
    return total
