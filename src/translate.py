"""English → Spanish food vocabulary for typed product names.

The name model learned its vocabulary from mostly Spanish product names, so
English words carry little signal ("chicken breast" → B, "pechuga de pollo" → E).
Translating the words first lets English names use what the model learned.

Rules (mirrored exactly in web/model.js, checked by scripts/parity_test.mjs):
  1. lower-case; split into words (letters/digits/apostrophes) and separators
  2. longest multi-word phrase from en_es.json["phrases"] first
  3. then single words from ["words"]; a plural falls back to its singular
     (-ies → -y, -es, -s) when only the singular is listed
  4. unknown words are kept as typed (Spanish names pass through unchanged)
"""
import json
import re
from functools import lru_cache
from pathlib import Path

VOCAB = Path(__file__).resolve().parent / "en_es.json"
TOKEN = re.compile(r"[\w']+", re.UNICODE)


@lru_cache(maxsize=1)
def _vocab():
    v = json.loads(VOCAB.read_text(encoding="utf-8"))
    phrases = {tuple(k.replace("-", " ").split()): val for k, val in v["phrases"].items()}
    return phrases, v["words"], max(len(k) for k in phrases)


def _word(w: str, words: dict) -> str | None:
    if w in words:
        return words[w]
    for suffix, repl in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suffix) and len(w) > len(suffix) + 2 and w[: -len(suffix)] + repl in words:
            return words[w[: -len(suffix)] + repl]
    return None


def to_spanish(text: str) -> str:
    phrases, words, longest = _vocab()
    toks = TOKEN.findall(str(text).lower().replace("-", " "))
    out, i = [], 0
    while i < len(toks):
        for n in range(min(longest, len(toks) - i), 1, -1):
            if tuple(toks[i:i + n]) in phrases:
                out.append(phrases[tuple(toks[i:i + n])])
                i += n
                break
        else:
            out.append(_word(toks[i], words) or toks[i])
            i += 1
    return " ".join(out)


if __name__ == "__main__":
    import sys
    print(to_spanish(" ".join(sys.argv[1:]) or "Chicken breast"))
