# What the evaluation measures

An application can return ten blue shoes and still miss the nearest blue shoes according to its embedding model. It can also retrieve all ten nearest products even when a shopper would prefer others. The evaluation checks these questions separately.

## Product and query selection

The base collection contains 1,215,854 unique US products from the [official Amazon ESCI dataset](https://github.com/amazon-science/esci-data). Each document uses the trimmed title and brand. All engines share the same normalized 768-dimensional DenseOn vectors. Brand and color come from ESCI. The numeric field and stock flag are synthetic, derived from product IDs with seed 20261126. They provide repeatable filters and updates without representing prices or observed inventory.

The development set contains 700 tuning and 300 validation queries. The two held-out sets contain 1,000 queries and 300 separate one- or two-word queries. The ID manifests in [configs](configs) let a reviewer check overlap without redistributing the queries. A shared query ID or identical normalized text is different from two queries expressing similar intent. The split procedure cannot rule out every overlap in meaning.

## Ranking and filtering

The relevance score, nDCG@10, gives more credit to strong matches near the top. ESCI labels a product for a particular query as Exact, Substitute, Complement or Irrelevant. The evaluation assigns 3, 2, 1 or 0 points respectively. A product with no label for that query also receives zero points. Its actual relevance remains unknown. Two Exact matches earn the same credit, so their labels cannot tell us which one a shopper would prefer.

The hybrid pipeline combines up to 100 keyword candidates and 100 vector candidates. It combines either their ranks or their normalized scores. A relevance difference can arise from the model, text processing, candidate selection, fusion or reranking. The study did not isolate all those contributions or optimize each engine with an equal tuning budget.

For approximate nearest-neighbor search, the reference comes from scoring every eligible vector. Recall measures the fraction of the exact neighbors that appeared in the returned list. Filter violations and short lists have separate checks. The first phase used a cutoff of ten and 200 validation queries per confirmation case. The category extension requested up to 100 neighbors. Its 20 validation queries were crossed with 30 filters without matching each filter to the query's meaning. Repeated requests cannot establish how a new index build or a broader query sample would behave.

## Filter menus and updates

A number such as Blue (184) beside a filter counts all products that match the chosen keyword rule and other filters. When counting color options, the application drops the current color selection and keeps the other selections. The first phase used 20 query texts. For LanceDB, Milvus and Pinecone, the application counted from a separate catalog copy. In that phase the same counting code also produced the expected values for those integrations. A bug shared by both calculations could go undetected.

The category extension adds an independent calculation for the counts. Its 15 cases include only five query texts and a whole-catalog case. It uses externally supplied Qwen4 assignments to top-level Google taxonomy categories plus Unidentifiable. The checks compare results with those assignments. They cannot establish whether a human would choose the same category. The extension uses synthetic changes to 66 records in disposable indexes and restores the original values.

The original update check polls a filtered vector search for a particular ID. A missing ID can mean that a deletion became visible or that approximate search missed the product. An unchanged search may repeat the same miss. A direct record lookup would help distinguish these possibilities.

## Timing and scope

The original self-hosted services and separate load client ran in Google Cloud us-central1-a. Pinecone used us-central1 and Turbopuffer used us-east4, so the latter included a cross-region network path. Modal encoded the documents. The category checks ran serially on the serving VM. The reranking tests replayed fixed candidates at depths 50 and 100. Their timings do not estimate full search latency with concurrent model calls.

The traffic mixture and thresholds were study choices. Successful-request latency, errors and exact-neighbor recall each describe a particular deployment and workload. Controlled restarts give limited evidence about recovery. The study did not test regional failover, validate monthly production costs or establish a general reliability ranking.
