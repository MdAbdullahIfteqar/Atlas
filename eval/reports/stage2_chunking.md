# Stage 2: chunking comparison

FAISS flat index, all-MiniLM-L6-v2, first 100 frozen test questions.

| chunker | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| fixed | 0.910 | 0.980 | 0.980 | 0.941 |
| recursive | 0.920 | 0.970 | 0.980 | 0.946 |
| semantic | 0.850 | 0.960 | 0.980 | 0.900 |
