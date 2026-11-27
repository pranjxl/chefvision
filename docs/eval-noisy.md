Self-retrieval benchmark: 100 queries over 5000 recipes, 60% of ingredients revealed, 1 wrong ingredient(s) added, backend 'sentence-transformers/all-MiniLM-L6-v2', weights Weights(coverage=0.45, usage=0.2, similarity=0.2, missing=0.15, prior=1.0).

| Method | Recall@1 | Recall@5 | Recall@10 | MRR | ms/query |
|---|---|---|---|---|---|
| Coverage only (naive) | 0.300 | 0.770 | 0.920 | 0.476 | 695.8 |
| Overlap (coverage + usage + missing) | 0.820 | 1.000 | 1.000 | 0.896 | 696.2 |
| Semantic only | 0.340 | 0.470 | 0.540 | 0.399 | 1904.4 |
| Hybrid (all signals) | 0.870 | 1.000 | 1.000 | 0.922 | 728.3 |

Proxy metric: the target recipe is in the corpus; ranks beyond 50 count as misses.
