"""
FR2: Text Preprocessing Module
Lowercase -> punctuation removal -> stopword removal -> tokenization
No external corpus downloads needed (uses sklearn's built-in stopword list),
so it works offline out of the box.
"""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers-noise, remove stopwords."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return _SPACE_RE.sub(" ", " ".join(tokens)).strip()


def tokenize(text: str):
    return clean_text(text).split()


if __name__ == "__main__":
    sample = "The product was absolutely amazing!"
    print(f"Input : {sample}")
    print(f"Output: {clean_text(sample)}")
