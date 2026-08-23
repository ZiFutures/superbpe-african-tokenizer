"""
src/superbpe/data/pipeline.py  (Section 4.7 Pipeline Orchestrator)
"""

from pathlib import Path

from .loaders import CC100Loader, MasakhaneLoader, WikipediaLoader
from .loaders import OPUSLoader, FLORESLoader, AfroLMLoader
# JW300Loader intentionally excluded — see its docstring in loaders.py
# (copyright: JW.org prohibits text/data mining; Masakhane discontinued its
# use for the same reason).

LOADER_CLASSES = [
    CC100Loader, MasakhaneLoader, WikipediaLoader,
    OPUSLoader, FLORESLoader, AfroLMLoader
]


def build_corpus(lang: str, data_root: Path, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(output_path, 'w', encoding='utf-8') as out:
        for LoaderClass in LOADER_CLASSES:
            loader = LoaderClass(lang=lang, data_root=data_root)
            try:
                loader.download()
                for doc in loader.stream():
                    out.write(doc.model_dump_json() + '\n')
                    total += 1
            except Exception as e:
                # A single failing source should not take down the whole
                # corpus build — log and move on to the next loader.
                print(f'[{lang}] {LoaderClass.__name__} failed: {e}')
    print(f'[{lang}] Wrote {total:,} documents to {output_path}')
    return total
