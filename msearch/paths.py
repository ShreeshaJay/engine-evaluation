"""Where data, caches, and outputs live.

Everything downloaded or generated goes under one data root, taken from the
``MSEARCH_DATA`` environment variable. When the variable is unset the default is
``~/msearch-data``. Nothing under the data root belongs in the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "MSEARCH_DATA"
DEFAULT_DIRNAME = "msearch-data"

# Files committed with the code, resolved relative to this package so they work
# from any clone.
CODE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_SET_CSV = CODE_DIR / "configs" / "golden-set.csv"


def data_root(override: str | os.PathLike | None = None) -> Path:
    """Return the data root, creating it if needed.

    Precedence: an explicit ``override``, then ``MSEARCH_DATA``, then
    ``~/msearch-data``.
    """
    if override is not None:
        root = Path(override)
    elif os.environ.get(ENV_VAR):
        root = Path(os.environ[ENV_VAR])
    else:
        root = Path.home() / DEFAULT_DIRNAME
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def raw_dir(dataset: str, root: Path | None = None) -> Path:
    return _sub(root, "raw", dataset)


def derived_dir(dataset: str, root: Path | None = None) -> Path:
    return _sub(root, "derived", dataset)


def corpus_dir(name: str, root: Path | None = None) -> Path:
    return _sub(root, "corpora", name)


def cache_dir(kind: str, root: Path | None = None) -> Path:
    return _sub(root, "cache", kind)


def runs_dir(root: Path | None = None) -> Path:
    return _sub(root, "runs")


def eval_dir(root: Path | None = None) -> Path:
    return _sub(root, "eval")


def labels_dir(root: Path | None = None) -> Path:
    return _sub(root, "labels")


def _sub(root: Path | None, *parts: str) -> Path:
    base = root if root is not None else data_root()
    path = base.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
