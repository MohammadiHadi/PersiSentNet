"""Persian text normalization, deduplication keys and file integrity helpers."""
import hashlib
import pathlib
import re
import unicodedata

URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION = re.compile(r"(?<![\w@])@[\w.]+", re.UNICODE)
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
# Persian normalization only; punctuation, negation, emoji, ZWNJ and digits are
# retained in the model input. A more conservative punctuation-insensitive key
# is used for duplicate detection (not as the model input).
LETTER_MAP = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک"})

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s)).translate(LETTER_MAP)
    s = EMAIL.sub(" [EMAIL] ", s)
    s = URL.sub(" [URL] ", s)
    s = MENTION.sub(" [USER] ", s)
    return " ".join(s.split())

def dedup_key(s: str) -> str:
    s = normalize(s).casefold()
    # Ignore whitespace (including half-space) and punctuation variations,
    # but preserve sentiment-bearing symbol/emoji content.
    return "".join(c for c in s if not c.isspace() and c != "\u200c" and not unicodedata.category(c).startswith("P"))

