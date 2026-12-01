"""Move the corpus index into the cluster vector store, then spot-check it against FAISS.

    uv run python scripts/migrate_index.py --chunker fixed --uri http://localhost:19530
    uv run python scripts/migrate_index.py --store pgvector --dsn postgresql://... --read-dsn ...

Resumable: progress is kept in data/processed/migrate_<store>_<chunker>.json; rerun the same
command after a crash. --restart starts over. Exits 1 if the spot check's recall@5 < 0.95.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    """Parse args, migrate, spot-check."""
    from atlas.data.pubmedqa import load_eval
    from atlas.embed.st import Embedder
    from atlas.retrieve.indexes import index_dir
    from atlas.stores.factory import get_store
    from atlas.stores.faiss_store import FaissStore
    from atlas.stores.migrate import load_saved, migrate, spot_check

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunker", default="fixed")
    ap.add_argument("--store", default="milvus", choices=["milvus", "pgvector"])
    ap.add_argument("--uri", default="http://localhost:19530", help="Milvus write endpoint")
    ap.add_argument("--read-uri", default=None, help="Milvus read endpoint (optional)")
    ap.add_argument("--collection", default="atlas_chunks")
    ap.add_argument("--dsn", default=None, help="pgvector primary DSN")
    ap.add_argument("--read-dsn", default=None, help="pgvector replica DSN")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--restart", action="store_true", help="ignore saved progress")
    args = ap.parse_args()

    source = index_dir(args.chunker)
    chunks, vectors = load_saved(source)
    dim = int(vectors.shape[1])
    if args.store == "milvus":
        cfg = {
            "type": "milvus",
            "uri": args.uri,
            "read_uri": args.read_uri,
            "collection": args.collection,
            "dim": dim,
        }
    else:
        cfg = {"type": "pgvector", "dsn": args.dsn, "read_dsn": args.read_dsn, "dim": dim}
    target = get_store(cfg)
    state = ROOT / "data" / "processed" / f"migrate_{args.store}_{args.chunker}.json"
    if args.restart and state.exists():
        state.unlink()
    print(f"{len(chunks)} chunks from {source} -> {args.store}")
    migrate(chunks, vectors, target, state, args.batch_size)
    print(f"target now holds {target.count()} chunks")

    model = (source / "embed_model.txt").read_text(encoding="utf-8").strip()
    questions = [r["question"] for r in load_eval()[: args.queries]]
    recall = spot_check(
        FaissStore.load(source), target, Embedder(model_name=model).encode(questions)
    )
    print(f"spot check: recall@5 = {recall:.3f} over {len(questions)} queries")
    return 0 if recall >= 0.95 else 1


if __name__ == "__main__":
    raise SystemExit(main())
