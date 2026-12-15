"""Official ESCI facet normalization and explicitly synthetic test attributes."""
import hashlib
import unicodedata

SYNTHETIC_SEED = 20261126
SYNTHETIC_MAX_EXCLUSIVE = 100_000
TOP_VALUES = 100


def normalize_facet(value):
    """Preserve case and meaning; NFC and trim only. Blank/missing stays null."""
    if value is None:
        return None
    value = unicodedata.normalize("NFC", str(value)).strip()
    return value or None


def synthetic_attributes(product_id: str, revision: int = 0):
    """Versioned SHA-256 values; never Python hash(), price, rating, or real stock."""
    if not isinstance(product_id, str) or not product_id:
        raise ValueError("product_id must be a nonempty string")
    if not isinstance(revision, int) or revision < 0:
        raise ValueError("revision must be a nonnegative integer")

    def number(field):
        payload = f"engine-eval:v1:{SYNTHETIC_SEED}:{field}:{revision}:{product_id}"
        return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")

    return {
        "synthetic_value": number("synthetic_value") % SYNTHETIC_MAX_EXCLUSIVE,
        "synthetic_in_stock": number("synthetic_in_stock") % 10 < 8,
    }


def practical_facet(value, retained):
    """Typed keys prevent literal values 'other'/'missing' colliding with buckets."""
    if value is None:
        return ("missing", None)
    return ("value", value) if value in retained else ("other", None)
