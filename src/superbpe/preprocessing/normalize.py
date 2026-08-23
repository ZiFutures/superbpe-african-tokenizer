"""
src/superbpe/preprocessing/normalize.py  (Section 5.2 Unicode Normalization)
"""

import re
import unicodedata

SCRIPT_NFC = {'latin', 'latin_tonal', 'cushitic'}  # NFC for these
SCRIPT_NFD = {'ethiopic'}                           # NFD for Ethiopic (Amharic)


def normalize_unicode(text: str, script: str) -> str:
    form = 'NFD' if script in SCRIPT_NFD else 'NFC'
    text = unicodedata.normalize(form, text)
    # Collapse any sequence of whitespace to a single space (Step 2 of the
    # order of operations is folded in here, since both are pure text ops).
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def validate_yoruba_diacritics(text: str) -> bool:
    # Yoruba uses dot-below vowels and tone marks
    # A document with zero diacritics is likely transliterated or low quality
    diacritic_chars = set('àáèéìíòóùúẹọṣ')
    chars_in_text = set(text.lower())
    return bool(chars_in_text & diacritic_chars)
