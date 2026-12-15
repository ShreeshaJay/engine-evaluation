# Source and deployment guide

## Offline review

The [README](README.md) has the only commands needed for review. The core dependency versions match the Python 3.11 environment used to check this export. The [preflight package list](configs/preflight-requirements.txt) records a historical environment, including optional packages. Engine service versions are in [versions.json](configs/versions.json).

The repository root contains the local `msearch` package. Scripts resolve it relative to this checkout. The source includes the ESCI loader, query splits, scoring, significance tests, run representation, BM25 retriever and vector index interfaces. There is no dependency on a separate installation of the book package.

## Input preparation for a future run

Keep all inputs and outputs outside Git. The following example assumes a dedicated environment with `MSEARCH_DATA` set to an external directory and `RUN_ROOT` set to a new external run directory. Use a shell with those variables set. The paths below use POSIX shell syntax.

Place the three official files from [Amazon ESCI](https://github.com/amazon-science/esci-data) under `$MSEARCH_DATA/raw/esci/`. The [source configuration](msearch/config.py) gives the pinned revision and file hashes.

- `shopping_queries_dataset_products.parquet`
- `shopping_queries_dataset_examples.parquet`
- `shopping_queries_dataset_sources.csv`

The following commands build query splits, check the cohort, prepare a base catalog and extract the available relevance labels. They are separate from offline verification.

```sh
python -c 'from msearch.splits import build_splits; build_splits()'
python src/check_inputs.py --data-root "$MSEARCH_DATA" --output "$RUN_ROOT/input-check.json"
python src/prepare_inputs.py --data-root "$MSEARCH_DATA" --output "$RUN_ROOT/inputs"
python src/prepare_qrels.py --data-root "$MSEARCH_DATA" --inputs "$RUN_ROOT/inputs"
```

The short query IDs come from the saved study order, cross-checked across two configurations. Preparation looks up their text in the official splits. The main held-out and development ID lists come from the study configuration. Preparation checks the generated development assignments against the saved list. The base catalog omits category fields by default so it can feed the separate category workflow.

## Cloud stages

The source is organized by measurement stage. The account owner supplies cloud infrastructure, access controls, engine deployment, storage, transfers and cleanup. The original one-off orchestration and recovery scripts depended on retired resources. The repository does not recreate those accounts or machines.

1. [Modal encoding](infra/modal_encode.py) reads staged Parquet files from an existing volume named by `ENGINE_EVAL_MODAL_VOLUME`. The corpus mode uses a half-open shard interval. All 25 shards and the queries need matching float32 arrays under `$RUN_ROOT/embeddings`. Preserve input order and the model revision, prefixes, pooling and normalization recorded in the encoder.
2. [Exact references](src/experiment_inputs.py) uses the input shards and embeddings. Its default and `--confirmation` modes write separate reference directories. The quality runner defaults to the confirmation directory. [External BM25 preparation](src/cloud_prepare.py) builds the keyword index for integrations that use it.
3. Use disposable cloud deployments for [ingestion](src/ingest.py) and [quality checks](src/quality.py). The [retrieval settings](configs/retrieval-settings.json) describe the tested index configurations and lexical fusion weights. They omit endpoints and outcomes. A fresh quality run writes its own selection file. Its optional `--frozen-selection` argument expects a complete prior selection record, including its validation outcome.
4. [Serving](src/serve.py), [load generation](src/performance.py), [filtered retrieval](src/filtered_benchmark.py), [updates](src/update_load.py) and [reranking](src/rerank_benchmark.py) depend on the prepared artifacts and running services. Keep request timing separate from startup, query encoding and model replay. Some Linux helpers assume a mount at `/data/engine-evaluation`, systemd, Kubernetes or container tooling on dedicated cloud machines.
5. [Category preparation](src/category_prepare.py) needs the original base shards, unchanged embeddings, a new output directory and a separately supplied read-only CSV with `product_id,google_taxonomy_id,category`. It checks the exact historical file digest. The labels are unavailable from this repository. Skip this extension without that file. Stage the original embedding arrays under the extension root before using [the category runner](src/category_experiment.py). The [category settings](configs/category-search-settings.json) store the adapter values used in that phase. Their meanings vary by engine. Pinecone controls its own search effort.

## Environment and optional dependencies

| Component | Inputs |
| --- | --- |
| Service and load client | `ENGINE_EVAL_HOST` for the private serving address, defaulting to loopback. Use the appropriate endpoint or bind argument where exposed. Replace the Weaviate example reranker address with a reachable internal service. |
| Dedicated host operations | `ENGINE_EVAL_DEDICATED_HOST` must match the approved disposable VM hostname for guarded restart and diagnostic scripts. Other live scripts can also change service state. |
| Managed services | Inject `PINECONE_API_KEY` or `TURBOPUFFER_API_KEY` outside Git. Supply a dedicated project, an explicit budget and a persistent meter directory through `ENGINE_EVAL_METER_DIR`. The [meter](adapters/managed_meter.py) expects `admission.json`. The saved budgets and [prices](configs/prices.json) are historical examples. |
| Optional GCS transfers | `ENGINE_EVAL_BUCKET` and VM service account access. Downloads check object hashes. |
| Engine-specific clients | Install only the client needed on each host. Study versions include `lancedb==0.41.0`, `pymilvus==3.0.3`, `weaviate-client==4.25.0`, `psycopg[binary]==3.3.9` and `pgvector==0.5.1`. |
| Model and plot tools | Modal for the remote encoder. PyTorch, Transformers, ONNX and ONNX Runtime for local model export on the serving VM. Matplotlib for plots. These stages have separate runtime requirements. |

The [Vespa configuration](configs/vespa), [Weaviate values](configs/weaviate-values.yaml), [Milvus compose file](infra/milvus.yml) and [PostgreSQL image definition](infra/postgres/Dockerfile) are deployment examples. They assume an isolated network and need environment-specific setup. Keep provider data, usage logs, generated reports and model files in external storage. Review any future measurement against the [method limits](METHODS.md).
