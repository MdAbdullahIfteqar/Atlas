# Stage 4: retrieval recipes

First 300 frozen test questions. Best by recall@5: **hybrid_rerank**.

| recipe | recall_at_5 | mrr | rag_accuracy | rag_macro_f1 | rag_faithfulness |
|---|---|---|---|---|---|
| dense | 0.967 | 0.928 | - | - | - |
| hybrid | 0.973 | 0.938 | - | - | - |
| hybrid_rerank (best) | 0.977 | 0.952 | - | - | - |

## Vector store bake-off

| store | n_vectors | index_time_s | query_p50_ms | query_p95_ms | recall_at_10 | filter_ok | status |
|---|---|---|---|---|---|---|---|
| faiss | 38172 | 0.06722430000081658 | 4.380200000014156 | 5.692835000809283 | 1.0 | True | ok |
| chroma | 38172 | 52.29773270001169 | 12.27594999363646 | 27.986975006933793 | 0.9925 | True | ok |
| pgvector | 38172 | 48.7377937999845 | 1.6534500027773902 | 3.2078650183393624 | 0.975 | True | ok |
| weaviate | 38172 | 19.36453160000383 | 3.155400001560338 | 4.8616450090776215 | 0.9905000000000002 | True | ok |
| milvus | 38172 | 11.057117300020764 | 4.470549989491701 | 7.028180002816955 | 0.9525 | True | ok |
| pinecone |  |  |  |  |  |  | skipped: PINECONE_API_KEY is not set (add it to .env) |
