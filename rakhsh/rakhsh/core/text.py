"""Persian-aware normalisation, tokenisation, vocabulary and hashed featurisation."""
from __future__ import annotations
import math
import re
import zlib
from collections import Counter
from typing import Iterable

import numpy as np

from ..config import FeaturizerConfig

_CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و",
    "\u200c": " ", "\u200f": " ", "‌": " ", "-": " ", "_": " ",
    **{chr(0x06F0 + i): str(i) for i in range(10)},   # Persian digits
    **{chr(0x0660 + i): str(i) for i in range(10)},   # Arabic digits
})
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_TOKEN = re.compile(r"\w+", re.UNICODE)
_FA_ELONG = re.compile(r"([\u0600-\u06FF])\1{2,}")
_LAT_ELONG = re.compile(r"([a-z])\1{2,}")
_RE_URL = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(com|org|net|io|ir|dev|ai|sh|site|example)\b)", re.I)
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.I)
_RE_PATH = re.compile(r"(?:^|\s)(?:~?/|/[\w.-]+/|[a-zA-Z]:\\|\S+\.(?:py|ts|js|rs|go|sql|json|jsonl|yaml|yml|env|sh|md|html|css|db|sqlite)\b)")
_RE_TRACE = re.compile(r"\b(traceback|typeerror|valueerror|attributeerror|keyerror|modulenotfounderror|syntaxerror|fatal:|errno|exception:|error\s+\d{3,4}|status\s*\d{3}|failed to connect)\b", re.I)
_RE_CODE = re.compile(r"(`[^`]+`|\b(?:def|class|const|let|import|select|from|where|return|curl|sudo|chmod|git|docker|npm|pip)\b|=>|==|!=)")
_RE_LONGNUM = re.compile(r"\b\d{4,}\b")
_RE_NUM = re.compile(r"\d")

STOPWORDS = frozenset("""
و در به از که این آن با را برای است هست بود شد شده می ها های یک تا بر یا هم نیز اش ای
فیلم فیلمی درباره داستان کسی چیزی خود او آنها ما شود شوند کند کنند کرده دارد دارند باید
پس روی زیر بین همه یکی دیگر ی سال اند چه چرا چطور کجا کی آیا چی رو میشه هست؟ بود؟ بودن
the a an of and or to in on at for is are was were be been it this that with as by from what
who when where why how which do does did not no yes i you he she we they me my your his her its
""".split())

_SENT = re.compile(r"(?<=[\.!؟\?;؛])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text.translate(_CHAR_MAP))
    return text.lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


class Vocab:
    """Output vocabulary of the sparse head (the 'spike' neurons) + doc-side lexical weights."""

    def __init__(self, terms: list[str], idf: np.ndarray):
        self.terms = terms
        self.index = {t: i for i, t in enumerate(terms)}
        self.idf = idf.astype(np.float32)

    def __len__(self) -> int:
        return len(self.terms)

    @classmethod
    def build(cls, docs: Iterable[str], max_size: int | None = None) -> "Vocab":
        docs = [set(content_tokens(d)) for d in docs]
        df = Counter(t for d in docs for t in d)
        terms = sorted(df) if not max_size or len(df) <= max_size else \
            sorted(t for t, _ in df.most_common(max_size))
        n = len(docs)
        idf = np.array([math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms])
        return cls(terms, idf)

    def lexical(self, texts: list[str]) -> np.ndarray:
        """Doc-side sparse vectors: (1+log tf)*idf, L2-normalised. Shape (N, V)."""
        m = np.zeros((len(texts), len(self)), dtype=np.float32)
        for i, txt in enumerate(texts):
            for t, c in Counter(content_tokens(txt)).items():
                j = self.index.get(t)
                if j is not None:
                    m[i, j] = (1 + math.log(c)) * self.idf[j]
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-8
        return m

    def lexical_sparse(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Same weights as `lexical` but as (indices, values) – memory-safe for big corpora."""
        items = [(self.index[t], (1 + math.log(c)) * self.idf[self.index[t]])
                 for t, c in Counter(content_tokens(text)).items() if t in self.index]
        if not items:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        idx, val = map(np.array, zip(*items))
        return idx.astype(np.int64), (val / (np.linalg.norm(val) + 1e-8)).astype(np.float32)

    def densify(self, rows: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        m = np.zeros((len(rows), len(self)), np.float32)
        for i, (idx, val) in enumerate(rows):
            m[i, idx] = val
        return m

    def to_dict(self) -> dict:
        return {"terms": self.terms, "idf": self.idf.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(d["terms"], np.array(d["idf"]))


class HashedFeaturizer:
    """Hashed word, optional bigram, char n-gram, and structural feature extractor."""

    def __init__(self, cfg: FeaturizerConfig):
        self.cfg = cfg

    def _clean_words(self, text: str) -> list[str]:
        norm = normalize(text)
        if self.cfg.structural:
            norm = _FA_ELONG.sub(r"\1", norm)
            norm = _LAT_ELONG.sub(r"\1\1", norm)
        return _TOKEN.findall(norm)

    def _meta_feats(self, raw: str, words: list[str]) -> list[str]:
        out = []
        if "?" in raw or "؟" in raw:
            out.append("m:qmark")
        if "!" in raw:
            out.append("m:excl")
        if _RE_URL.search(raw):
            out.append("m:url")
        if _RE_EMAIL.search(raw):
            out.append("m:email")
        if _RE_PATH.search(raw):
            out.append("m:path")
        if _RE_TRACE.search(raw):
            out.append("m:trace")
        if _RE_CODE.search(raw):
            out.append("m:code")
        norm_digits = raw.translate(_CHAR_MAP)
        if _RE_NUM.search(norm_digits):
            out.append("m:num")
        if _RE_LONGNUM.search(norm_digits):
            out.append("m:longnum")
        n = len(words)
        out.append("m:len_s" if n <= 3 else ("m:len_m" if n <= 12 else "m:len_l"))
        return out

    def _feats(self, text: str, prefix: str = "") -> Counter:
        c: Counter = Counter()
        words = self._clean_words(text)
        for i, w in enumerate(words):
            if self.cfg.use_words:
                c[prefix + "w:" + w] += 1
            if self.cfg.use_bigrams and i + 1 < len(words):
                c[prefix + "b:" + w + "_" + words[i + 1]] += 1
            if not prefix:  # char n-grams on main text only; prev_text uses words+bigrams
                padded = f"<{w}>"
                for n in self.cfg.char_ngrams:
                    for j in range(max(1, len(padded) - n + 1)):
                        c["c:" + padded[j:j + n]] += 1
        if self.cfg.structural and not prefix:
            for m in self._meta_feats(text, words):
                c[m] += 1
        return c

    def _hash(self, feat: str) -> tuple[int, float]:
        h = zlib.crc32(feat.encode("utf-8")) & 0xFFFFFFFF
        j = h % self.cfg.dim
        sign = -1.0 if (self.cfg.signed_hash and (h & 0x80000000)) else 1.0
        return j, sign

    def sparse_input(self, text: str, role: str | None = None,
                     prev_text: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        acc: dict[int, float] = {}
        feats = self._feats(text)
        for f, v in feats.items():
            j, sign = self._hash(f)
            acc[j] = acc.get(j, 0.0) + sign * (1.0 + math.log(v))
        if role:
            r = role.strip().lower()
            if r:
                j, sign = self._hash("r:" + r)
                acc[j] = acc.get(j, 0.0) + sign * 1.5
                if self.cfg.structural:
                    for m in ("m:url", "m:qmark", "m:code", "m:trace"):
                        if m in feats:
                            jm, sm = self._hash(f"r:{r}+{m}")
                            acc[jm] = acc.get(jm, 0.0) + sm * 1.2
        if prev_text and prev_text.strip():
            for f, v in self._feats(prev_text, prefix="p:").items():
                j, sign = self._hash(f)
                acc[j] = acc.get(j, 0.0) + 0.45 * sign * (1.0 + math.log(v))
        if not acc:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        idx = np.fromiter(acc.keys(), np.int64)
        val = np.fromiter(acc.values(), np.float32)
        return idx, val / (np.linalg.norm(val) + 1e-8)

    def word_features(self, text: str) -> list[tuple[str, list[tuple[int, float]]]]:
        """Map each unique token in text to its hashed (bucket, signed_weight) pairs for fast attribution."""
        words = self._clean_words(text)
        if not words:
            return []
        per_word: dict[str, list[tuple[int, float]]] = {}
        for i, w in enumerate(words):
            lst = per_word.setdefault(w, [])
            if self.cfg.use_words:
                lst.append(self._hash("w:" + w))
            if self.cfg.use_bigrams and i + 1 < len(words):
                h = self._hash("b:" + w + "_" + words[i + 1])
                lst.append((h[0], 0.5 * h[1]))
                per_word.setdefault(words[i + 1], []).append((h[0], 0.5 * h[1]))
            padded = f"<{w}>"
            for n in self.cfg.char_ngrams:
                for j in range(max(1, len(padded) - n + 1)):
                    lst.append(self._hash("c:" + padded[j:j + n]))
        return list(per_word.items())

    def sparse(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        return self.sparse_input(text)

    def densify(self, rows) -> np.ndarray:
        x = np.zeros((len(rows), self.cfg.dim), np.float32)
        for i, (idx, val) in enumerate(rows):
            if len(idx):
                x[i, idx] = val
        return x

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.densify([self.sparse_input(t) for t in texts])
