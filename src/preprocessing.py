"""
Preprocessing utilities for Roman Urdu + English code-mixed text.

Roman Urdu is a *transliteration* of Urdu into Latin script, so the same word
is often spelled many different ways (e.g. "acha", "acha", "achaa", "acha g",
"achha" all mean "good/ok"). This module handles:

  1. Basic cleaning (URLs, mentions, emojis, punctuation, digits)
  2. Elongation normalization ("sahiiii" -> "sahi")
  3. Slang / spelling-variant normalization via a curated lookup dictionary
  4. Roman Urdu + English stopword removal
  5. A lightweight code-mixing ratio estimator (Urdu-token % vs English-token %)
"""

import re
import string

# ---------------------------------------------------------------------------
# 1. Roman Urdu stopwords (function words that carry little sentiment signal)
#    Compiled from common Roman Urdu corpora + manual curation.
# ---------------------------------------------------------------------------
ROMAN_URDU_STOPWORDS = {
    "hai", "hain", "ho", "hoon", "hun", "tha", "thi", "the", "ka", "ke", "ki",
    "ko", "ky", "kay", "kyun", "kyu", "kyunke", "kyu k", "ku", "kuch", "koi",
    "ye", "yeh", "wo", "woh", "yehi", "wohi", "is", "us", "in", "un", "se",
    "sy", "say", "mein", "me", "main", "mai", "hum", "ham", "tum", "aap", "ap",
    "wo", "un", "unka", "iska", "uska", "aur", "or", "ya", "yaa", "agar",
    "magar", "lekin", "per", "par", "pr", "to", "toh", "bhi", "b", "sab",
    "sath", "sy", "liye", "lye", "waly", "wala", "wali", "wale", "hoga",
    "hogi", "honge", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "diya",
    "diye", "di", "kiya", "kia", "kar", "krna", "karna", "krta", "karta",
    "krte", "karte", "hoti", "hota", "hotay", "abi", "abhi", "phir", "fir",
    "jo", "jis", "jo b", "kis", "kese", "kaise", "kesy", "waisay", "waisy",
    "itna", "itni", "itne", "bohot", "bht", "bahut", "zyada", "thora",
    "thoda", "sirf", "bas", "hi", "na", "nahi", "nhi", "nai", "haan", "han",
    "ji", "g", "acha", "achaa",
}

ENGLISH_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "am", "i", "you", "he",
    "she", "it", "we", "they", "this", "that", "of", "in", "on", "at", "to",
    "for", "and", "or", "but", "with", "as", "by", "from", "so", "if", "not",
    "no", "do", "does", "did", "be", "been", "being", "have", "has", "had",
}

STOPWORDS = ROMAN_URDU_STOPWORDS | ENGLISH_STOPWORDS

# ---------------------------------------------------------------------------
# 2. Slang / spelling-variant normalization dictionary
#    Maps the many transliteration variants seen in the data to one canonical
#    spelling. Not exhaustive by design -- covers the highest-frequency
#    variants found during EDA. Extend this dict as new variants are found.
# ---------------------------------------------------------------------------
SLANG_MAP = {
    "acha": "acha", "achaa": "acha", "acchaa": "acha", "achha": "acha",
    "acho": "acha", "achy": "acha",
    "bohot": "bohot", "bht": "bohot", "bahut": "bohot", "boht": "bohot",
    "zabardast": "zabardast", "zabrdast": "zabardast", "zbrdst": "zabardast",
    "shukriya": "shukriya", "shukria": "shukriya", "thanku": "thanks",
    "thnx": "thanks", "thx": "thanks",
    "krna": "karna", "krta": "karta", "krte": "karte", "kr": "kar",
    "nhi": "nahi", "nai": "nahi", "nahin": "nahi",
    "kya": "kya", "kia": "kya", "kea": "kya",
    "acha g": "acha", "theek": "theek", "thek": "theek", "tik": "theek",
    "thik": "theek",
    "gud": "good", "gr8": "great", "luv": "love", "plz": "please",
    "pls": "please", "u": "you", "ur": "your", "r": "are",
    "bakwas": "bakwas", "bakwaas": "bakwas", "bkwas": "bakwas",
    "bura": "bura", "buraa": "bura", "burra": "bura",
    "khraab": "kharab", "kharaab": "kharab", "khrab": "kharab",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s']")
ELONGATION_RE = re.compile(r"(.)\1{2,}")  # 3+ repeated chars -> collapse to 2
MULTISPACE_RE = re.compile(r"\s+")


def normalize_elongation(token: str) -> str:
    """'sahiiii' -> 'sahii' -> then dictionary/stem handles the rest."""
    return ELONGATION_RE.sub(r"\1\1", token)


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Full cleaning pipeline for one raw review/comment string."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()

    tokens = text.split()
    tokens = [normalize_elongation(t) for t in tokens]
    tokens = [SLANG_MAP.get(t, t) for t in tokens]

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    return " ".join(tokens)


def code_mix_ratio(text: str, english_vocab: set) -> float:
    """
    Rough heuristic: fraction of tokens that match a known English dictionary
    word (case-insensitive). The remainder is treated as Roman Urdu / other.
    This is only a proxy for code-mixing intensity, used for EDA, not a
    language identifier.
    """
    tokens = text.lower().split()
    if not tokens:
        return 0.0
    eng = sum(1 for t in tokens if t in english_vocab)
    return eng / len(tokens)
