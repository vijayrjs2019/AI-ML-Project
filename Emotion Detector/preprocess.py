"""Same cleaning steps as the notebook, shared by training and the API."""
import string
import nltk
from nltk.corpus import stopwords

try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
_PUNCT = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    text = text.lower()
    text = text.translate(_PUNCT)
    text = "".join(c for c in text if not c.isdigit())
    text = "".join(c for c in text if c.isascii())
    return " ".join(w for w in text.split() if w not in STOP_WORDS)
