from pydantic import BaseModel, field_validator
from typing import Optional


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
        supported = {'sw', 'zu', 'yo', 'ig', 'ha', 'am', 'so', 'wo'}
        if v not in supported:
            raise ValueError(f'Unsupported language code: {v}')
        return v
