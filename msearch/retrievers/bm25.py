"""BM25 over concatenated product fields, using the pure-Python ``bm25s`` library.

The defaults are deliberately untuned: Lucene's BM25 variant with k1 1.5 and b
0.75, lowercasing, the ``bm25s`` default word pattern (two or more word
characters), its English stopword list, and no stemming. Fields are joined into
one text with no field weights. Tuning all of this is Chapter 3's subject.

An index is cached under ``<data root>/cache/bm25/`` keyed by the corpus
fingerprint and the configuration, so a rebuilt corpus or a changed setting
never reuses a stale index.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .. import paths
from ..run import Run

DEFAULT_SPLITTER = r"(?u)\b\w\w+\b"


@dataclass(frozen=True)
class BM25Config:
    fields: tuple[str, ...] = ("product_title",)
    k1: float = 1.5
    b: float = 0.75
    method: str = "lucene"
    lowercase: bool = True
    splitter: str = DEFAULT_SPLITTER
    stopwords: str | None = "english"
    # A PyStemmer algorithm name such as "english", or None. PyStemmer is not a
    # declared dependency; install it to use stemming.
    stemmer: str | None = None
    field_separator: str = "\n"

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def _tokenizer(cfg: BM25Config):
    from bm25s.tokenization import Tokenizer

    stem = None
    if cfg.stemmer:
        try:
            import Stemmer  # PyStemmer
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("stemming needs PyStemmer: pip install PyStemmer") from e
        stem = Stemmer.Stemmer(cfg.stemmer).stemWords
    return Tokenizer(lower=cfg.lowercase, splitter=cfg.splitter, stopwords=cfg.stopwords or [], stemmer=stem)


@dataclass
class BM25Retriever:
    cfg: BM25Config
    doc_ids: list[str]
    tokenizer: object
    model: object
    corpus_fingerprint: str | None = None
    name: str = "bm25"
    build_stats: dict = field(default_factory=dict)

    @classmethod
    def from_texts(
        cls,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        cfg: BM25Config = BM25Config(),
        corpus_fingerprint: str | None = None,
        show_progress: bool = False,
    ) -> "BM25Retriever":
        import bm25s

        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts differ in length")
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("duplicate document IDs")
        tok = _tokenizer(cfg)
        ids = tok.tokenize(list(texts), update_vocab=True, return_as="ids", show_progress=show_progress)
        model = bm25s.BM25(k1=cfg.k1, b=cfg.b, method=cfg.method)
        model.index(tok.to_tokenized_tuple(ids), show_progress=show_progress)
        stats = {
            "documents": len(doc_ids),
            "vocabulary": len(tok.get_vocab_dict()),
            "empty_documents": int(sum(1 for d in ids if not d)),
        }
        return cls(cfg, [str(d) for d in doc_ids], tok, model, corpus_fingerprint, build_stats=stats)

    @classmethod
    def from_corpus(cls, corpus, cfg: BM25Config = BM25Config(), show_progress: bool = True) -> "BM25Retriever":
        missing = [f for f in cfg.fields if f not in corpus.frame.columns]
        if missing:
            raise KeyError(f"corpus {corpus.name!r} has no fields {missing}")
        texts = corpus.texts(list(cfg.fields), sep=cfg.field_separator)
        return cls.from_texts(corpus.ids, texts, cfg, corpus.fingerprint, show_progress)

    @classmethod
    def cached(cls, corpus, cfg: BM25Config = BM25Config(), root: Path | None = None) -> "BM25Retriever":
        """Load the index for ``corpus`` and ``cfg`` from the cache, building it if absent."""
        d = paths.cache_dir("bm25", root) / f"{corpus.name}-{corpus.fingerprint}-{cfg.key()}"
        if (d / "msearch.json").exists():
            return cls.load(d)
        r = cls.from_corpus(corpus, cfg)
        r.save(d)
        return r

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        tmp = directory.with_name(directory.name + ".part")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        self.model.save(str(tmp), show_progress=False)
        self.tokenizer.save_vocab(str(tmp))
        (tmp / "doc_ids.json").write_text(json.dumps(self.doc_ids))
        (tmp / "msearch.json").write_text(json.dumps(self.config(), indent=2))
        if directory.exists():
            shutil.rmtree(directory)
        tmp.rename(directory)

    @classmethod
    def load(cls, directory: str | Path) -> "BM25Retriever":
        import bm25s

        directory = Path(directory)
        meta = json.loads((directory / "msearch.json").read_text())
        cfg = BM25Config(**{**meta["bm25"], "fields": tuple(meta["bm25"]["fields"])})
        tok = _tokenizer(cfg)
        tok.load_vocab(str(directory))
        model = bm25s.BM25.load(str(directory), show_progress=False, verbosity=0)
        doc_ids = json.loads((directory / "doc_ids.json").read_text())
        return cls(cfg, doc_ids, tok, model, meta.get("corpus_fingerprint"), build_stats=meta.get("build", {}))

    def config(self) -> dict:
        import bm25s

        return {
            "retriever": "bm25",
            "library": f"bm25s {bm25s.__version__}",
            "bm25": {**asdict(self.cfg), "fields": list(self.cfg.fields)},
            "corpus_fingerprint": self.corpus_fingerprint,
            "build": self.build_stats,
        }

    def search(self, queries: Mapping[str, str], k: int, n_threads: int = 0) -> Run:
        """Top ``k`` per query. Documents with a score of zero share no term with
        the query and are dropped, so a run can hold fewer than ``k`` results."""
        qids = [str(q) for q in queries]
        if not qids:
            return Run({}, self.name)
        kk = min(k, len(self.doc_ids))
        tokens = self.tokenizer.tokenize(
            [queries[q] for q in queries], update_vocab=False, return_as="ids", show_progress=False
        )
        docs, scores = self.model.retrieve(
            self.tokenizer.to_tokenized_tuple(tokens), k=kk, show_progress=False, n_threads=n_threads
        )
        ids = np.asarray(self.doc_ids)
        results = {}
        for qid, d_row, s_row in zip(qids, docs, scores):
            keep = s_row > 0
            results[qid] = list(zip(ids[d_row[keep]].tolist(), s_row[keep].astype(float).tolist()))
        return Run.from_scores(results, self.name)
