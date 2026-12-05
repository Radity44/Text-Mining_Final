import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# --- Inisialisasi ---
_stop_factory = StopWordRemoverFactory()
_stopwords = set(_stop_factory.get_stop_words())
_stopwords.update(["suaracom", "jakarta", "baca", "juga", "kata", "ujar",
                   "jelas", "mengatakan", "redaksi", "suara", "com"])

_stem_factory = StemmerFactory()
_stemmer = _stem_factory.create_stemmer()

SLANG_DICT = {
    "gk": "tidak", "gak": "tidak", "ga": "tidak", "tdk": "tidak",
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "dlm": "dalam",
    "pd": "pada", "dr": "dari", "sdh": "sudah", "blm": "belum",
    "krn": "karena", "bgt": "banget", "jd": "jadi", "tp": "tapi",
    "trs": "terus", "bs": "bisa", "dg": "dengan", "kpd": "kepada",
}

_stem_cache: dict = {}


def step_cleaning(text: str) -> str:
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def step_casefolding(text: str) -> str:
    return text.lower()


def step_tokenizing(text: str) -> list:
    return text.split()


def step_normalisasi(tokens: list) -> list:
    return [SLANG_DICT.get(tok, tok) for tok in tokens]


def step_stopword(tokens: list) -> list:
    return [t for t in tokens if t not in _stopwords and len(t) > 2]


def step_stemming(tokens: list) -> list:
    result = []
    for tok in tokens:
        if tok not in _stem_cache:
            _stem_cache[tok] = _stemmer.stem(tok)
        stemmed = _stem_cache[tok]
        if stemmed and stemmed not in _stopwords:
            result.append(stemmed)
    return result


def preprocess_stepwise(text: str) -> dict:
    """Kembalikan hasil tiap tahap untuk ditampilkan di halaman Preprocessing."""
    if not isinstance(text, str):
        return {}

    s1 = step_cleaning(text)
    s2 = step_casefolding(s1)
    s3 = step_tokenizing(s2)
    s4 = step_normalisasi(s3)
    s5 = step_stopword(s4)
    s6 = step_stemming(s5)

    return {
        "1_cleaning": s1,
        "2_casefolding": s2,
        "3_tokenizing": s3,
        "4_normalisasi": s4,
        "5_stopword": s5,
        "6_stemming": s6,
        "clean_text": " ".join(s6),
    }


def preprocess_text(text: str) -> str:
    """Pipeline cepat full preprocessing, kembalikan string bersih."""
    if not isinstance(text, str):
        return ""
    s = step_cleaning(text)
    s = step_casefolding(s)
    tokens = step_tokenizing(s)
    tokens = step_normalisasi(tokens)
    tokens = step_stopword(tokens)
    tokens = step_stemming(tokens)
    return " ".join(tokens)
