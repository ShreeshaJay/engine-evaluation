"""Pinned dataset sources and the defaults every chapter shares.

Changing a value here changes results, so each one is recorded in the outputs
that depend on it and in the design notes.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Dataset sources, pinned to a commit of the original host.
# ---------------------------------------------------------------------------

ESCI_COMMIT = "7916cdf6ab75a462e77f20ab40428a10923998d5"
WANDS_COMMIT = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    # Expected SHA-256 and size. None means "not pinned"; the downloader then
    # records the observed value in the manifest without checking it.
    sha256: str | None = None
    size: int | None = None


_ESCI_LFS = f"https://media.githubusercontent.com/media/amazon-science/esci-data/{ESCI_COMMIT}/shopping_queries_dataset"
_ESCI_RAW = f"https://raw.githubusercontent.com/amazon-science/esci-data/{ESCI_COMMIT}/shopping_queries_dataset"
_WANDS_RAW = f"https://raw.githubusercontent.com/wayfair/WANDS/{WANDS_COMMIT}/dataset"

# The ESCI parquet files are Git LFS objects; their hashes and sizes come from the
# LFS pointer files at the pinned commit.
DATASETS: dict[str, list[RemoteFile]] = {
    "esci": [
        RemoteFile(
            "shopping_queries_dataset_examples.parquet",
            f"{_ESCI_LFS}/shopping_queries_dataset_examples.parquet",
            "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
            51286808,
        ),
        RemoteFile(
            "shopping_queries_dataset_products.parquet",
            f"{_ESCI_LFS}/shopping_queries_dataset_products.parquet",
            "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
            1108857465,
        ),
        RemoteFile(
            "shopping_queries_dataset_sources.csv",
            f"{_ESCI_RAW}/shopping_queries_dataset_sources.csv",
            "a5fed8ecc016443de40bf3c63098f0e3f23bbe4daa4236f1c38b8c3184778c50",
            1682802,
        ),
    ],
    "wands": [
        RemoteFile(
            "product.csv",
            f"{_WANDS_RAW}/product.csv",
            "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
            90621131,
        ),
        RemoteFile(
            "query.csv",
            f"{_WANDS_RAW}/query.csv",
            "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
            19942,
        ),
        RemoteFile(
            "label.csv",
            f"{_WANDS_RAW}/label.csv",
            "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
            5736234,
        ),
    ],
}

# ---------------------------------------------------------------------------
# Label scales. Grades are stored as integers.
# ---------------------------------------------------------------------------

ESCI_GRADES = {"E": 3, "S": 2, "C": 1, "I": 0}
WANDS_GRADES = {"Exact": 2, "Partial": 1, "Irrelevant": 0}


@dataclass(frozen=True)
class Scale:
    """A graded relevance scale.

    ``relevant_min`` is the default threshold for binary metrics (recall,
    precision, MRR): a grade at or above it counts as relevant.
    """

    name: str
    max_grade: int
    relevant_min: int


ESCI_SCALE = Scale("esci", max_grade=3, relevant_min=3)
WANDS_SCALE = Scale("wands", max_grade=2, relevant_min=2)
NIST_SCALE = Scale("nist", max_grade=3, relevant_min=2)

# Gain mappings for nDCG, keyed by scale name, then by mapping name. "grade" uses
# the integer grade as the gain and is the default. "esci-paper" is the mapping
# used in the ESCI paper (Reddy et al., 2022): E 1.0, S 0.1, C 0.01, I 0.
GAIN_MAPPINGS: dict[str, dict[str, dict[int, float]]] = {
    "esci": {
        "grade": {3: 3.0, 2: 2.0, 1: 1.0, 0: 0.0},
        "esci-paper": {3: 1.0, 2: 0.1, 1: 0.01, 0: 0.0},
        "exponential": {3: 7.0, 2: 3.0, 1: 1.0, 0: 0.0},
    },
    "wands": {
        "grade": {2: 2.0, 1: 1.0, 0: 0.0},
        "exponential": {2: 3.0, 1: 1.0, 0: 0.0},
    },
    "nist": {
        "grade": {3: 3.0, 2: 2.0, 1: 1.0, 0: 0.0},
        "exponential": {3: 7.0, 2: 3.0, 1: 1.0, 0: 0.0},
    },
}
DEFAULT_GAIN = "grade"

# ---------------------------------------------------------------------------
# Splits, golden set, and corpora.
# ---------------------------------------------------------------------------

SPLIT_SEED = 20261115
DEV_FRACTION = 0.10

GOLDEN_SEED = 20261115
GOLDEN_SIZE = 1000
# Query length in whitespace-separated tokens; each bucket is (low, high) inclusive.
LENGTH_BUCKETS: list[tuple[int, int]] = [(1, 2), (3, 4), (5, 7), (8, 10_000)]

LAPTOP_SEED = 20261115
LAPTOP_TRAIN_QUERIES = 3000
LAPTOP_DEV_QUERIES = 2000
LAPTOP_TARGET_SIZE = 200_000

PRODUCT_FIELDS = [
    "product_id",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
]

# ---------------------------------------------------------------------------
# Evaluation.
# ---------------------------------------------------------------------------

DEFAULT_CUTOFFS = [10, 100]
RANDOMIZATION_ROUNDS = 10_000
BOOTSTRAP_ROUNDS = 10_000
EVAL_SEED = 20261115
