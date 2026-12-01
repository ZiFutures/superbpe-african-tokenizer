from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, field_validator

LANGUAGES_YAML = Path(__file__).resolve().parents[3] / 'configs' / 'languages.yaml'


@lru_cache(maxsize=1)
def supported_languages() -> frozenset:
    """Language codes come from configs/languages.yaml, so adding a language
    there is enough (no second list to keep in sync)."""
    with open(LANGUAGES_YAML, encoding='utf-8') as f:
        return frozenset(yaml.safe_load(f)['languages'])


class CorpusDocument(BaseModel):
    id: str                      # unique identifier: {lang}_{source}_{index}
    language: str                # ISO 639-1 code
    source: str                  # data source name
    text: str                    # raw document text (UTF-8)
    char_count: int              # character count
    word_count: int              # whitespace-delimited word count
    script: str                  # script type: latin / latin_tonal / ethiopic
    quality_score: Optional[float] = None   # 0.0 to 1.0, computed in Stage 2

    @field_validator('text')
    @classmethod
    def text_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('Document text must not be empty')
        return v

    @field_validator('language')
    @classmethod
    def language_must_be_supported(cls, v):
        if v not in supported_languages():
            raise ValueError(f'Unsupported language code: {v} (add it to configs/languages.yaml)')
        return v
