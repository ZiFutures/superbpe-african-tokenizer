"""
src/superbpe/tokenizer/vocab_tokenizer.py

Encode text with a flat vocabulary by finding the fewest tokens that spell it.

The text is a chain of character positions; every vocabulary entry that
matches at position i is an edge i -> j. With every edge costing one token,
the shortest path from the start to the end is the smallest possible number
of tokens. We solve it right-to-left with dynamic programming over a trie.

Learned from studying the competition-winning tokenizer by Team Bangweulu
(github.com/AtfiWiam/C10-team-Bangweulu), written fresh here. We use the same
encoder for every vocabulary we compare, so differences come from the
vocabularies, not from how they are applied.

Two input modes:
  - prepend_space=True: our tokenizers mark the start of every word with a
    leading space (Metaspace in stage 3), so we add one at the start of the text.
  - markers=True: the Bangweulu vocabulary spells every non-ASCII character as
    an ASCII marker like "[U+00F4 LATIN SMALL LETTER O WITH CIRCUMFLEX]".
"""

import json
import unicodedata
from pathlib import Path

_END = ''  # trie key that marks "a token ends here"


def to_markers(text: str) -> str:
    """Spell non-ASCII characters the way the Bangweulu vocabulary does."""
    out = []
    for ch in text:
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.append(f'[U+{ord(ch):04X} {unicodedata.name(ch, "UNKNOWN")}]')
    return ''.join(out)


class VocabTokenizer:
    def __init__(self, token_to_id: dict, prepend_space: bool = False,
                 markers: bool = False, name: str = 'vocab'):
        self.token_to_id = {t: int(i) for t, i in token_to_id.items() if t}
        self.prepend_space = prepend_space
        self.markers = markers
        self.name = name
        self.root = {}
        for token, tid in self.token_to_id.items():
            node = self.root
            for ch in token:
                node = node.setdefault(ch, {})
            node[_END] = tid

    @classmethod
    def load(cls, path, name=None):
        """Load either our export format or the Bangweulu flat format."""
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if 'token_to_id' in data:  # our export (see 04_train_superbpe.py)
            return cls(data['token_to_id'], prepend_space=data.get('prepend_space', False),
                       markers=data.get('markers', False), name=name or data.get('name', 'vocab'))
        # Bangweulu: flat {token: id}, non-ASCII written as markers
        markers = any(t.startswith('[U+') or '[U+' in t for t in list(data)[:5000])
        return cls(data, markers=markers, name=name or 'vocab')

    def prepare(self, text: str) -> str:
        text = unicodedata.normalize('NFC', text)
        if self.markers:
            text = to_markers(text)
        if self.prepend_space and not text.startswith(' '):
            text = ' ' + text
        return text

    def encode(self, text: str) -> list:
        """Return token strings (ids are not needed for counting)."""
        s = self.prepare(text)
        n = len(s)
        if n == 0:
            return []
        cost = [0] * (n + 1)
        nxt = [0] * n
        root = self.root
        for i in range(n - 1, -1, -1):
            best, best_j = 1 + cost[i + 1], i + 1  # single character fallback
            node = root.get(s[i])
            j = i + 1
            while node is not None and j < n:
                node = node.get(s[j])
                if node is None:
                    break
                j += 1
                if _END in node and 1 + cost[j] < best:
                    best, best_j = 1 + cost[j], j
                    if best == 1:
                        break
            cost[i], nxt[i] = best, best_j
        tokens, i = [], 0
        while i < n:
            tokens.append(s[i:nxt[i]])
            i = nxt[i]
        return tokens

    def count(self, text: str) -> int:
        return len(self.encode(text))
