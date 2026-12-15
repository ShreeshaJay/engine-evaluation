"""Retrievers: anything with ``search(queries, k) -> Run``.

``queries`` maps query ID to query text. Implementations live in submodules and
are imported directly, so heavy dependencies load only when used.
"""

from .base import Retriever

__all__ = ["Retriever"]
