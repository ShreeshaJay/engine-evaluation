# Product search engine evaluation

This repository contains the code for comparing nine product search configurations on the US portion of Amazon ESCI. It covers OpenSearch, Qdrant, Weaviate, Milvus, LanceDB Embedded, Vespa, PostgreSQL with pgvector, Turbopuffer and Pinecone.

Start with [the eight-part article series](https://shreeshajagadeesh.substack.com/p/search-engine-evaluation-methodology), [the methods and limitations](METHODS.md) or [the source guide](SETUP.md). You can inspect the evaluation and run the offline checks without the book repository, a dataset, a cloud account or a running engine.

## Check a fresh clone

Use Python 3.11 and a clean virtual environment. From the repository root, run the following commands after activating the environment.

```sh
python -m pip install -r requirements.txt
python -I -B verify.py
```

The verifier checks the Python sources, imports every bundled [msearch module](msearch) from this checkout, checks the query ID lists and nine engine settings, then runs the unit tests with synthetic data. The scheduler tests use a temporary loopback HTTP server. Provider requests and infrastructure commands in the tests use mocks. The verifier blocks external Python socket connections and subprocess launches during the checks.

These tests cover code behavior. They cannot confirm a deployed engine version, reproduce a benchmark score or establish serving capacity.

## Where to start reading

| Question | Implementation |
| --- | --- |
| Which products and queries are included? | [Official inputs](src/prepare_inputs.py), [splits](msearch/splits.py), [relevance labels](src/prepare_qrels.py) |
| How are keyword and vector results combined and scored? | [Pipeline](src/quality.py), [fusion and exact search](src/retrieval_math.py), [metrics](msearch/metrics.py), [paired comparisons](src/compare_results.py) |
| Which products count toward a filter choice? | [Counting rules](src/facet_reference.py), [facet tests](src/facet_benchmark.py), [category checks](src/category_experiment.py) |
| Which components does each integration need? | [Adapters](adapters), [serving code](src/serve.py), [shared BM25](msearch/retrievers/bm25.py) |
| What happens under load, during updates or after a restart? | [Scheduler](src/open_loop.py), [load](src/performance.py), [updates](src/update_benchmark.py), [restart checks](src/cold_prepare.py) |
| How does reranking change the first page? | [Candidate replay](src/rerank_benchmark.py), [reranker service](src/rerank_sidecar.py) |

## Scope of this copy

The export includes the evaluation scripts, the relevant shared Python code, configuration files, selected deployment examples and synthetic tests. It leaves out the manuscript, drafts, private Git history, credentials, cloud ownership records, account-specific orchestration, billing records and measured outputs. It contains query IDs and split metadata only. Product and query text, category assignments, embeddings and model weights stay external.

The scripts under `src` and `infra` include live operations that can create resources, write to indexes, restart services or incur charges. Some are command-line programs that execute on import. Use the verifier above for offline review. The [setup guide](SETUP.md) explains what a separate cloud deployment would require. No infrastructure is provisioned by cloning or checking this repository.
