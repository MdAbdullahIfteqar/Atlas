"""Fill an empty Milvus collection from the local FAISS index (the Docker stack's first start).

    python scripts/load_milvus.py --uri http://milvus:19530          # run by `milvus-load`

The stack's Milvus starts with an empty volume, so the API would have nothing to search. This
one-shot job copies the saved FAISS index (chunks + vectors, read back, not re-embedded) into
the collection, then exits. It's idempotent: when the collection already holds every chunk it
does nothing, so restarting the stack costs a second, not a reload.

Unlike scripts/migrate_index.py it needs no embedding model (no spot check), so it runs in the
slim atlas-api image, and it keeps its resume state in /tmp, not in data/processed/ (that file
tracks the migration to the development Milvus).
"""

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    """Load the collection unless it's already complete; 0 on success."""
    from atlas.retrieve.indexes import index_dir
    from atlas.stores.migrate import load_saved, migrate
    from atlas.stores.milvus_store import MilvusStore

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uri", default="http://milvus:19530")
    ap.add_argument("--collection", default="atlas_chunks")
    ap.add_argument("--chunker", default="fixed")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    source = index_dir(args.chunker)
    if not source.exists():
        print(f"no FAISS index at {source}: build it first (see docs/USER_GUIDE.md, 2.3)")
        return 1
    chunks, vectors = load_saved(source)
    target = MilvusStore(uri=args.uri, collection=args.collection, dim=vectors.shape[1])
    have = target.count()
    if have >= len(chunks):
        print(f"{args.collection} already holds {have} chunks: nothing to do")
        return 0
    print(f"{args.collection}: {have}/{len(chunks)} chunks, loading from {source}")
    if have:  # a partial load from an interrupted run: start clean rather than guess
        target.reset()
    state = Path(tempfile.gettempdir()) / f"load_milvus_{args.collection}.json"
    state.unlink(missing_ok=True)
    migrate(chunks, vectors, target, state, batch_size=args.batch_size)
    print(f"done: {target.count()} chunks in {args.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
