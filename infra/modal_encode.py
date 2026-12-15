"""CPU control on laptop; all model loading and GPU inference execute on Modal."""
from pathlib import Path
import json
import modal

MODEL = "lightonai/DenseOn"
REVISION = "cb9947ebccb33862d24e3c7ca2edb25e51acd887"
import os
VOLUME = os.environ["ENGINE_EVAL_MODAL_VOLUME"]
app = modal.App("eng-eval-encode")
volume = modal.Volume.from_name(VOLUME)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.9.1", "transformers==4.57.3", "sentence-transformers==5.1.2", "numpy==2.4.6", "pyarrow==26.0.1", "pandas==3.1.1")
         .env({"HF_HOME": "/data/hf-cache", "TOKENIZERS_PARALLELISM": "false"}))


@app.function(image=image, gpu="A10", cpu=2, memory=16384, volumes={"/data": volume}, timeout=1800, max_containers=1, scaledown_window=10, retries=0)
def encode(mode: str = "pilot", shard_start: int = 0, shard_end: int = 1):
    import gc
    import hashlib
    import importlib.metadata
    import time
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    from sentence_transformers import SentenceTransformer

    start = time.monotonic()
    root = Path("/data")
    assert mode in {"pilot", "corpus", "queries"}
    cfg = {"model": MODEL, "revision": REVISION, "dimension": 768, "pooling": "CLS", "normalize": True, "max_length": 512, "dtype": "float32", "batch_size": 128, "query_prefix": "query: ", "document_prefix": "document: "}
    device = torch.cuda.get_device_name(0)
    print(f"Encoder starting on {device}; mode={mode}", flush=True)
    torch.manual_seed(20261126)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32, attn_implementation="sdpa").to("cuda").eval()
    print("Pinned model loaded", flush=True)

    def batch_encode(texts, prefix):
        chunks = []
        with torch.inference_mode():
            for offset in range(0, len(texts), 128):
                tokens = tokenizer([prefix + t for t in texts[offset:offset+128]], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                result = F.normalize(model(**tokens).last_hidden_state[:, 0].float(), p=2, dim=1)
                chunks.append(result.cpu().numpy())
        return np.concatenate(chunks)

    report = {"mode": mode, "config": cfg, "hardware": device, "libraries": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "sentence-transformers", "numpy", "pyarrow"]}, "shards": []}
    output = root / "embeddings"
    output.mkdir(exist_ok=True)
    if mode == "pilot":
        frame = pd.read_parquet(root / "inputs/pilot.parquet")
        texts = frame.text.tolist()
        actual = batch_encode(texts[:32], "document: ")
        reference = SentenceTransformer(MODEL, revision=REVISION, device="cuda")
        reference.max_seq_length = 512
        expected = reference.encode(["document: " + t for t in texts[:32]], prompt="", batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        report["reference_max_abs_error"] = float(np.max(np.abs(actual - expected)))
        report["reference_min_cosine"] = float(np.min(np.sum(actual * expected, axis=1)))
        if report["reference_max_abs_error"] > 1e-4 or report["reference_min_cosine"] < .99999:
            raise RuntimeError("Encoder disagrees with SentenceTransformer reference")
        del reference
        gc.collect()
        torch.cuda.empty_cache()
        batch_encode(texts[:128], "document: ")
        measurements = []
        for repeat in range(3):
            torch.cuda.synchronize()
            t = time.monotonic()
            vectors = batch_encode(texts, "document: ")
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t
            measurements.append({"repeat": repeat, "documents": len(texts), "seconds": elapsed, "documents_per_second": len(texts)/elapsed})
            print(json.dumps(measurements[-1]), flush=True)
        report["runs"] = measurements
        report["norm_max_error"] = float(np.max(np.abs(np.linalg.norm(vectors, axis=1)-1)))
        report["finite"] = bool(np.isfinite(vectors).all())
        report["shape"] = list(vectors.shape)
        assert report["finite"] and vectors.shape == (10000, 768)
        np.save(output / "pilot.npy", vectors)
    else:
        names = [f"corpus-{i:03d}" for i in range(shard_start, shard_end)] if mode == "corpus" else ["queries"]
        for name in names:
            t = time.monotonic()
            source = root / "inputs" / f"{name}.parquet"
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            target = output / f"{name}.npy"
            meta_file = output / f"{name}.json"
            if target.exists() and meta_file.exists():
                old = json.loads(meta_file.read_text())
                if old["config"] != cfg or old["source_sha256"] != source_hash:
                    raise RuntimeError("Existing vector configuration differs; refusing to overwrite")
                report["shards"].append({"name": name, "status": "already_complete", "rows": old["rows"]})
                continue
            frame = pd.read_parquet(source)
            field, prefix = ("text", "document: ") if mode == "corpus" else ("query", "query: ")
            vectors = batch_encode(frame[field].tolist(), prefix)
            assert vectors.shape == (len(frame), 768) and np.isfinite(vectors).all()
            assert np.max(np.abs(np.linalg.norm(vectors, axis=1)-1)) < 1e-5
            tmp = output / f"{name}.part.npy"
            np.save(tmp, vectors)
            tmp.replace(target)
            meta = {"name": name, "rows": len(frame), "config": cfg, "source_sha256": source_hash, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "seconds": time.monotonic()-t, "hardware": device}
            meta_file.write_text(json.dumps(meta, indent=2))
            volume.commit()
            report["shards"].append(meta)
    report["function_seconds"] = time.monotonic() - start
    report["compute_estimate_usd"] = report["function_seconds"] * (0.000306 + 2*0.0000131 + 16*0.00000222)
    report["cost_note"] = "Estimated allocated A10+2 physical cores+16GiB; excludes image build, storage, idle tail and billing reconciliation"
    volume.commit()
    return report


@app.local_entrypoint()
def main(mode: str = "pilot", shard_start: int = 0, shard_end: int = 1):
    result = encode.remote(mode, shard_start, shard_end)
    path = Path(__file__).resolve().parents[1] / "results" / f"encoding-{mode}-{shard_start:03d}-{shard_end:03d}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
