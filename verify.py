"""Check this checkout with synthetic fixtures only, with external calls disabled."""
from pathlib import Path
import csv
import contextlib
import io
import importlib
import json
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parent


def offline(event, args):
    # The asyncio unit tests use a temporary loopback server.
    if event == "socket.connect" and args[1][0] in ("127.0.0.1", "::1"):
        return
    if event == "socket.getaddrinfo" and args[0] in ("127.0.0.1", "::1"):
        return
    if event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"}:
        raise RuntimeError(f"Offline verification blocked {event}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so assertions remain active")
    # Python on Windows uses the system version command to populate this cache.
    platform.uname()
    sys.addaudithook(offline)
    sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "adapters")]
    for folder in ("src", "tests", "msearch", "adapters", "infra"):
        for path in (ROOT / folder).rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")

    for path in sorted((ROOT / "msearch").rglob("*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
        loaded = importlib.import_module(module)
        if Path(loaded.__file__).resolve() != path.resolve():
            raise RuntimeError(f"{module} came from outside this checkout")
    from msearch.splits import golden_fingerprint
    assert golden_fingerprint() == "6f6084f6d67a5abb93af130e8ab7331c56baaf1e2fc83a9f6153e85a0ace5e01"
    ids = set()
    for name, size in [("golden-set", 1000), ("short-query-ids", 300), ("dev-query-ids", 1000)]:
        with (ROOT / "configs" / (name + ".csv")).open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        group = {row["query_id"] for row in rows}
        assert len(rows) == len(group) == size and not group.intersection(ids), name
        ids.update(group)
    from compare_results import ENGINES
    assert set(json.loads((ROOT / "configs/category-search-settings.json").read_text())) == set(ENGINES)
    assert set(json.loads((ROOT / "configs/retrieval-settings.json").read_text())) == set(ENGINES)
    for path in sorted((ROOT / "adapters").glob("*.py")):
        importlib.import_module(path.stem)
    for module in ("check_inputs", "prepare_inputs", "prepare_qrels", "category_prepare",
                   "quality", "serve", "category_experiment", "rerank_benchmark"):
        importlib.import_module(module)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName("test_category_contract"))
    with contextlib.redirect_stdout(io.StringIO()):
        result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("Verified local imports, frozen ID lists, category settings and offline unit tests.")


if __name__ == "__main__":
    main()
