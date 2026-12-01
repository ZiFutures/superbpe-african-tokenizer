"""
src/superbpe/preprocessing/normalize.py  (Section 5.2 Unicode Normalization)
"""

import re
import unicodedata

SCRIPT_NFC = {'latin', 'latin_tonal', 'cushitic'}  # NFC for these
SCRIPT_NFD = {'ethiopic'}                           # NFD for Ethiopic (Amharic)

# Letters that show a text was written with proper tonal / dotted spelling.
# Fix (Dec 2026): Igbo used to be checked against the Yoruba set, so Igbo text
# with only ị / ụ / ṅ was wrongly thrown away.
TONAL_LETTERS = {
    'yo': set('àáèéìíòóùúẹọṣ'),
    'ig': set('ịọụṅàáèéìíòóùú'),
}


def normalize_unicode(text: str, script: str) -> str:
    form = 'NFD' if script in SCRIPT_NFD else 'NFC'
    text = unicodedata.normalize(form, text)
    # Collapse any sequence of whitespace to a single space (Step 2 of the
    # order of operations is folded in here, since both are pure text ops).
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def validate_tonal_diacritics(text: str, lang: str) -> bool:
    """A Yoruba or Igbo document with none of its language's special letters
    is likely transliterated or low quality. Other languages always pass."""
    letters = TONAL_LETTERS.get(lang)
    if not letters:
        return True
    return bool(set(unicodedata.normalize('NFC', text.lower())) & letters)


def validate_yoruba_diacritics(text: str) -> bool:
    """Kept for backwards compatibility. Use validate_tonal_diacritics."""
    return validate_tonal_diacritics(text, 'yo')
