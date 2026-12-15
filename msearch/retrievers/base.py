"""The retriever interface every chapter implements against."""

from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable

from ..run import Run


@runtime_checkable
class Retriever(Protocol):
    """Return the top ``k`` documents for each query as a :class:`Run`.

    ``queries`` maps query ID to query text. A query with no matching document
    appears in the run with an empty list, so evaluation counts it as a miss.
    ``config()`` returns everything needed to rebuild the retriever; it is
    written next to every run file.
    """

    name: str

    def search(self, queries: Mapping[str, str], k: int) -> Run: ...

    def config(self) -> dict: ...
