"""Bounded synthetic API correctness fixtures, never relevance/latency evidence.

Creates only uniquely named study resources, and deletes them in finally blocks.
No response headers or credentials are persisted. At most 500 HTTP requests.
"""
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
import requests

ROOT = Path(__file__).resolve().parents[1]
NAME = "eng-eval-smoke-20261126"
REPORT = {"fixture": "three synthetic documents and unit vectors; not ESCI or performance evidence", "checks": [], "http": [], "cleanup": {}}
COUNT = 0


def call(provider, method, url, payload=None, accepted=(200, 201, 202, 204)):
    global COUNT
    COUNT += 1
    if COUNT > 500:
        raise RuntimeError("fixture request cap exceeded")
    headers = ({"Authorization": "Bearer " + os.environ["TURBOPUFFER_API_KEY"]} if provider == "turbopuffer" else {"Api-Key": os.environ["PINECONE_API_KEY"], "X-Pinecone-Api-Version": "2026-07"})
    response = requests.request(method, url, headers=headers, json=payload, timeout=30, allow_redirects=False)
    REPORT["http"].append({"provider": provider, "method": method, "status": response.status_code})
    if response.status_code not in accepted:
        # Error bodies can contain echoed requests; redact known secrets defensively.
        message = response.text[:600]
        for name in ["TURBOPUFFER_API_KEY", "PINECONE_API_KEY"]:
            message = message.replace(os.environ[name], "[REDACTED]")
        raise RuntimeError(f"{provider} HTTP {response.status_code}: {message}")
    return response.json() if response.content else {}


def check(name, predicate, timeout=60):
    start = time.monotonic()
    while True:
        if predicate():
            REPORT["checks"].append({"name": name, "passed": True, "observed_within_seconds": time.monotonic()-start})
            return
        if time.monotonic()-start >= timeout:
            raise RuntimeError("fixture condition timed out: " + name)
        time.sleep(1)


def fixture():
    return [{"id": "a", "text": "red cotton shirt", "brand": "Alpha", "color": "red", "synthetic_value": 10, "synthetic_in_stock": True, "vector": [1., 0., 0.]},
            {"id": "b", "text": "blue cotton shirt", "brand": "Alpha", "color": "blue", "synthetic_value": 50, "synthetic_in_stock": False, "vector": [0., 1., 0.]},
            {"id": "c", "text": "red leather shoe", "brand": "Beta", "color": "red", "synthetic_value": 90, "synthetic_in_stock": True, "vector": [0., 0., 1.]}]


def turbopuffer():
    base = "https://gcp-us-east4.turbopuffer.com/v2/namespaces/" + NAME
    existing = call("turbopuffer", "GET", "https://gcp-us-east4.turbopuffer.com/v1/namespaces")
    if any(x.get("id") == NAME for x in existing.get("namespaces", [])):
        raise RuntimeError("Refusing to reuse existing smoke namespace")
    try:
        call("turbopuffer", "POST", base, {"upsert_rows": fixture(), "distance_metric": "cosine_distance", "schema": {"text": {"type": "string", "full_text_search": True}}})
        def query(payload):
            return call("turbopuffer", "POST", base + "/query", payload)
        q = {"rank_by": ["vector", "ANN", [1., 0., 0.]], "top_k": 1}
        check("turbopuffer/vector", lambda: query(q)["rows"][0]["id"] == "a")
        check("turbopuffer/filtered-vector-synthetic-range", lambda: query({**q, "filters": ["synthetic_value", "Gte", 80]})["rows"][0]["id"] == "c")
        check("turbopuffer/lexical", lambda: {x["id"] for x in query({"rank_by": ["text", "BM25", "shirt"], "top_k": 10})["rows"]} == {"a", "b"})
        counts = query({"aggregate_by": {"count": ["Count"]}, "group_by": ["brand"]})
        REPORT["turbopuffer_facet_response"] = counts
        groups = counts.get("aggregation_groups", [])
        assert {x["brand"]: x["count"] for x in groups} == {"Alpha": 2, "Beta": 1}, counts
        REPORT["checks"].append({"name": "turbopuffer/full-universe-brand-facet", "passed": True})
        call("turbopuffer", "POST", base, {"patch_rows": [{"id": "a", "synthetic_value": 99, "color": "green", "synthetic_in_stock": False}]})
        check("turbopuffer/partial-update-no-vector", lambda: query({**q, "filters": ["color", "Eq", "green"]})["rows"][0]["id"] == "a")
        call("turbopuffer", "POST", base, {"deletes": ["a"]})
        check("turbopuffer/delete", lambda: not query({**q, "filters": ["id", "Eq", "a"]})["rows"])
    finally:
        call("turbopuffer", "DELETE", base, accepted=(200, 202, 204, 404))
        REPORT["cleanup"]["turbopuffer"] = "delete_acknowledged"


def pinecone():
    control = "https://api.pinecone.io/indexes"
    existing = call("pinecone", "GET", control)
    if any(x["name"] == NAME for x in existing.get("indexes", [])):
        raise RuntimeError("Refusing to reuse existing smoke index")
    created = False
    try:
        description = call("pinecone", "POST", control, {"name": NAME, "deployment": {"deployment_type": "managed", "cloud": "gcp", "region": "us-central1"}, "read_capacity": {"mode": "OnDemand"}, "deletion_protection": "disabled", "schema": {"fields": {"text": {"type": "string", "full_text_search": {}}, "embedding": {"type": "dense_vector", "dimension": 3, "metric": "cosine"}}}})
        created = True
        check("pinecone/index-ready", lambda: call("pinecone", "GET", control+"/"+NAME).get("status", {}).get("ready", False), timeout=120)
        host = description["host"]
        assert host.endswith(".pinecone.io")
        base = "https://" + host + "/namespaces/fixture/documents/"
        docs = [{"_id": x["id"], "embedding": x["vector"], **{k:v for k,v in x.items() if k not in {"id", "vector"}}} for x in fixture()]
        call("pinecone", "POST", base+"upsert", {"documents": docs})
        def query(payload):
            return call("pinecone", "POST", base+"search", payload).get("matches", [])
        q = {"score_by": [{"type": "dense_vector", "fields": ["embedding"], "values": [1., 0., 0.]}], "top_k": 1}
        def ids(payload):
            return [x["_id"] for x in query(payload)]
        check("pinecone/vector", lambda: ids(q) == ["a"])
        check("pinecone/filtered-vector-synthetic-range", lambda: ids({**q, "filter": {"synthetic_value": {"$gte": 80}}}) == ["c"])
        check("pinecone/lexical", lambda: set(ids({"score_by": [{"type": "text", "fields": ["text"], "query": "shirt"}], "top_k": 10})) == {"a", "b"})
        call("pinecone", "POST", base+"update", {"documents": [{"_id": "a", "synthetic_value": 99, "color": "green", "synthetic_in_stock": False}]})
        check("pinecone/partial-update-no-vector", lambda: ids({**q, "filter": {"color": {"$eq": "green"}}}) == ["a"])
        call("pinecone", "POST", base+"delete", {"ids": ["a"]})
        check("pinecone/delete", lambda: ids(q) != ["a"])
    finally:
        if created:
            call("pinecone", "DELETE", control+"/"+NAME, accepted=(200, 202, 204, 404))
            REPORT["cleanup"]["pinecone"] = "delete_acknowledged"


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    REPORT["started_utc"] = datetime.now(timezone.utc).isoformat()
    for name, fn in [("turbopuffer", turbopuffer), ("pinecone", pinecone)]:
        try:
            fn()
        except Exception as exc:
            REPORT.setdefault("failures", []).append({"provider": name, "type": type(exc).__name__, "detail": str(exc)[:800]})
        (ROOT / "results/managed-smoke.json").write_text(json.dumps(REPORT, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(REPORT, indent=2))
    raise SystemExit(bool(REPORT.get("failures")))
