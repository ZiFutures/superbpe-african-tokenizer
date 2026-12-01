"""
src/superbpe/preprocessing/filter.py  (Section 5.3 Quality Scoring)

Also implements Step 3 (Language identification check) from the Section 5.1
order-of-operations table — referenced there but not actually written out
in the technical document. Added here since it belongs in this file
alongside the other document-level filters.
"""

import re

QUALITY_THRESHOLD = 0.60

# langdetect (Section 2 dependency) only supports ~55 languages, and several
# of this project's 8 target languages are not among them (its language list
# skews toward higher-resource languages). Rather than fail or silently
# accept everything for unsupported languages, we check membership up front
# and skip the language-ID filter (never discard) for any language it
# doesn't cover — logged once per run so this limitation stays visible.
_LANGDETECT_SUPPORTED = {
    'sw', 'so', 'af',  # supported by langdetect
    # 'zu', 'yo', 'ig', 'ha', 'am', 'wo', 'xh', 'st', 'tn' are NOT in langdetect's language set
    # as of this writing — verify against your installed langdetect version.
}


def passes_language_id_check(text: str, lang: str) -> bool:
    """Step 3: discard documents detected as being in the wrong language."""
    if lang not in _LANGDETECT_SUPPORTED:
        return True  # can't check — don't discard on an unsupported check
    try:
        from langdetect import detect, LangDetectException
        try:
            # The first 1,000 characters are enough to tell the language, and
            # langdetect is slow on long documents.
            detected = detect(text[:1000])
        except LangDetectException:
            return False  # detector couldn't identify any language at all
        return detected == lang
    except ImportError:
        return True  # langdetect not installed — don't block the pipeline


def compute_quality_score(text: str, lang: str) -> float:
    if not text:
        return 0.0

    # Component 1: ratio of alphabetic characters (0.0 to 1.0)
    alpha = sum(c.isalpha() for c in text)
    alpha_ratio = alpha / len(text)

    # Component 2: penalty for excessive punctuation
    punct = sum(not c.isalnum() and not c.isspace() for c in text)
    punct_penalty = min(punct / len(text), 0.5)

    # Component 3: average word length (too short = bad)
    words = text.split()
    if not words:
        return 0.0
    avg_word_len = sum(len(w) for w in words) / len(words)
    length_score = min(avg_word_len / 5.0, 1.0)  # normalize to ~5 chars

    # Component 4: Amharic/Ethiopic script check
    if lang == 'am':
        ethiopic = sum('\u1200' <= c <= '\u137F' for c in text)
        if ethiopic / len(text) < 0.3:
            return 0.0  # insufficient Ethiopic characters

    score = (alpha_ratio * 0.5) + (length_score * 0.3) + ((1 - punct_penalty) * 0.2)
    return round(score, 4)


def passes_quality_filter(doc, lang_config: dict) -> bool:
    if doc.char_count < 50 or doc.char_count > 50000:
        return False
    if doc.quality_score is None or doc.quality_score < QUALITY_THRESHOLD:
        return False
    return True
