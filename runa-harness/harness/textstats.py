"""Text measurements and deterministic claim-token checks."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Set

from .util import normalize, words

# ---------------------------------------------------------------- readability


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def split_sentences(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])[\"'\u201d\u2019)]*\s+(?=[\"'\u201c\u2018(]?[A-Z0-9])", text)
    return [p.strip() for p in parts if p.strip()]


def flesch_kincaid_grade(text: str) -> float:
    sentences = split_sentences(text) or [text]
    ws = words(text)
    if not ws:
        return 0.0
    syllables = sum(count_syllables(w) for w in ws)
    return 0.39 * (len(ws) / max(1, len(sentences))) + 11.8 * (syllables / len(ws)) - 15.59


def estimate_speech_seconds(text: str, wps: float = 2.6) -> float:
    return word_total(text) / wps


def word_total(text: str) -> int:
    return len(words(text))


# ------------------------------------------------------------ caption phrasing


def split_phrases(text: str, max_words: int = 5) -> List[str]:
    """Breaks narration into caption phrases that follow natural pauses."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    raw = re.split(r"(?<=[,;:.!?\u2014\u2013])\s+", text)
    phrases: List[str] = []
    for chunk in raw:
        ws = chunk.split()
        if not ws:
            continue
        if len(ws) <= max_words:
            phrases.append(chunk)
            continue
        parts = math.ceil(len(ws) / max_words)
        size = math.ceil(len(ws) / parts)
        for i in range(0, len(ws), size):
            phrases.append(" ".join(ws[i:i + size]))
    # merge a dangling one-word phrase into its neighbour when it fits
    merged: List[str] = []
    for ph in phrases:
        if merged and len(ph.split()) == 1 and len(merged[-1].split()) < max_words:
            merged[-1] = merged[-1] + " " + ph
        else:
            merged.append(ph)
    return merged


# ------------------------------------------------------ claim-token detection

NUMBER_WORDS: Dict[str, str] = {
    "zero": "0", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
    "million": "1000000", "billion": "1000000000", "dozen": "12",
}
DIGIT_TO_WORD = {v: k for k, v in NUMBER_WORDS.items()}

SUPERLATIVES = [
    "best", "better", "first", "fastest", "faster", "only", "most", "greatest", "leading", "ultimate",
    "finest", "largest", "biggest", "smallest", "easiest", "simplest", "strongest", "smartest", "safest",
    "cheapest", "lowest", "highest", "top", "unmatched", "unrivaled", "unrivalled", "perfect", "number one",
    "world's", "guaranteed", "proven", "revolutionary", "unique", "#1",
]

AWARD_STEMS = ["award", "winner", "winning", "prize", "bestsell", "best-sell", "acclaim", "nominat",
               "honored", "honoured", "recognized", "recognised", "certified"]

_COMMON_STARTERS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "in", "on", "at", "for", "with", "and",
    "but", "or", "so", "if", "when", "what", "why", "how", "who", "where", "which", "there", "here", "you",
    "your", "we", "our", "they", "their", "he", "she", "i", "my", "to", "from", "by", "of", "as", "is", "are",
    "was", "were", "be", "do", "does", "can", "will", "not", "no", "yes", "ever", "imagine", "think", "picture",
    "meet", "see", "discover", "try", "get", "let", "start", "ask", "say", "one", "some", "every", "each",
    "more", "less", "all", "any", "love", "now", "then", "just", "like", "learn", "take", "make", "find",
}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f'\u2019\-\.]*[A-Za-z\u00c0-\u024f]|[A-Za-z\u00c0-\u024f]", text)


def extract_numerals(text: str) -> List[str]:
    found = re.findall(r"\d[\d,\.]*\d|\d", text)
    out = [re.sub(r"[,\.]+$", "", f) for f in found]
    for w in re.findall(r"[A-Za-z]+", text.lower()):
        if w in NUMBER_WORDS:
            out.append(w)
    return out


def extract_quotes(text: str) -> List[str]:
    quotes = re.findall(r"[\"\u201c]([^\"\u201d]{2,})[\"\u201d]", text)
    return [q.strip() for q in quotes if q.strip()]


def extract_proper_names(text: str) -> List[str]:
    """Capitalised runs that are not just a sentence-opening word, plus acronyms."""
    names: List[str] = []
    # acronyms
    for acr in re.findall(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b", text):
        names.append(acr)
    # capitalised runs
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        toks = re.findall(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f'\u2019\-]*", sentence)
        i = 0
        run: List[str] = []
        positions: List[int] = []
        for idx, tok in enumerate(toks):
            if tok[0].isupper() and not tok.isupper():
                run.append(tok)
                positions.append(idx)
            else:
                if run:
                    _flush_run(run, positions, names)
                run, positions = [], []
        if run:
            _flush_run(run, positions, names)
        _ = i
    seen: Set[str] = set()
    unique: List[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return unique


def _flush_run(run: List[str], positions: List[int], names: List[str]) -> None:
    starts_sentence = positions[0] == 0
    if len(run) == 1:
        if starts_sentence:
            return  # a single capitalised word that opens a sentence is not evidence of a name
        names.append(run[0])
        return
    # multi-word run: drop a leading common word when it opens the sentence ("The", "Meet", ...)
    if starts_sentence and run[0].lower() in _COMMON_STARTERS and len(run) > 1:
        rest = run[1:]
        if len(rest) == 1 and rest[0].lower() in _COMMON_STARTERS:
            return
        names.append(" ".join(rest))
        return
    names.append(" ".join(run))


def find_superlatives(text: str) -> List[str]:
    norm = " " + normalize(text) + " "
    hits = []
    for term in SUPERLATIVES:
        t = normalize(term)
        if t.startswith("#") or "'" in t:
            if t in norm:
                hits.append(term)
        elif re.search(r"(?<![a-z])%s(?![a-z])" % re.escape(t), norm):
            hits.append(term)
    return hits


def find_awards(text: str) -> List[str]:
    norm = normalize(text)
    return [stem for stem in AWARD_STEMS if stem in norm]


class SourceIndex:
    """Fast membership tests against the normalised Source_Corpus."""

    def __init__(self, corpus_text: str):
        self.norm = normalize(corpus_text)
        self.tokens = set(re.findall(r"[a-z\u00c0-\u024f0-9]+", self.norm))
        self.padded = " " + re.sub(r"[^a-z\u00c0-\u024f0-9']+", " ", self.norm) + " "

    def contains_phrase(self, phrase: str) -> bool:
        n = normalize(phrase)
        if not n:
            return True
        if n in self.norm:
            return True
        flat = " " + re.sub(r"[^a-z\u00c0-\u024f0-9']+", " ", n).strip() + " "
        return flat in self.padded

    def contains_word(self, word: str) -> bool:
        return normalize(word) in self.tokens

    def contains_number(self, token: str) -> bool:
        t = token.lower()
        if t in NUMBER_WORDS:
            return self.contains_word(t) or self.contains_word(NUMBER_WORDS[t]) or (NUMBER_WORDS[t] in self.norm)
        if t in DIGIT_TO_WORD:
            return self.contains_word(DIGIT_TO_WORD[t]) or (t in self.norm)
        return t in self.norm or t.replace(",", "") in self.norm.replace(",", "")


def unsupported_tokens(text: str, index: SourceIndex) -> List[Dict[str, str]]:
    """Deterministic check of Requirement 8.4 and 7.7. Returns one record per token missing from the sources."""
    problems: List[Dict[str, str]] = []
    for q in extract_quotes(text):
        if not index.contains_phrase(q):
            problems.append({"kind": "quotation", "token": q})
    for n in extract_numerals(text):
        if not index.contains_number(n):
            problems.append({"kind": "numeral", "token": n})
    quote_text = " ".join(extract_quotes(text))
    for name in extract_proper_names(text):
        if name and name in quote_text:
            continue
        if index.contains_phrase(name):
            continue
        parts = re.findall(r"[A-Za-z\u00c0-\u024f'\u2019\-]+", name)
        if len(parts) > 1 and all(index.contains_word(p) for p in parts) and not name.isupper():
            continue  # every word is in the sources; the verifier model judges the combination
        problems.append({"kind": "proper_name", "token": name})
    for stem in find_awards(text):
        if stem not in index.norm:
            problems.append({"kind": "award", "token": stem})
    for term in find_superlatives(text):
        if not index.contains_phrase(term):
            problems.append({"kind": "superlative", "token": term})
    return problems
