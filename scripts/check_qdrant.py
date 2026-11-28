"""Connection check: Qdrant plus both embedding models, end to end.

  docker compose -f docker-compose.yml -f compose.extra.yml exec memory python scripts/check_qdrant.py

It creates a temporary collection with made-up sentences, searches it both ways and deletes
it. This is a test of the infrastructure, not the memory schema.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import store` works

from qdrant_client import models  # noqa: E402

from store import DENSE_SIZE, Store  # noqa: E402

NAME = "_connection_check"
TEXTS = ["The library closes early on public holidays.",
         "Parcel reference ZX-4821 is waiting at the front desk.",
         "We planted tomatoes and basil on the balcony."]


def main() -> int:
    store = Store(wait_seconds=10)
    client = store.client
    if client.collection_exists(NAME):
        client.delete_collection(NAME)
    client.create_collection(
        NAME,
        vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
        # IDF modifier: Qdrant weighs rare words higher, which BM25 needs
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    try:
        dense, sparse = store.embed_dense(TEXTS), store.embed_sparse(TEXTS)
        client.upsert(NAME, wait=True, points=[
            models.PointStruct(id=i, vector={"dense": d, "bm25": s}, payload={"text": t})
            for i, (t, d, s) in enumerate(zip(TEXTS, dense, sparse))])

        failed = 0
        # (vector name, query, index of the sentence that should come first)
        for using, query, want in (("dense", "when is the reading room shut?", 0),
                                   ("bm25", "ZX-4821", 1)):
            embed = store.embed_dense if using == "dense" else store.embed_sparse
            hits = client.query_points(NAME, query=embed([query], query=True)[0], using=using,
                                       limit=1).points
            ok = bool(hits) and hits[0].id == want
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {using:5}  {query!r} -> "
                  f"{hits[0].payload['text'] if hits else 'no result'}")
    finally:
        client.delete_collection(NAME)
    print("collection removed:", not client.collection_exists(NAME))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
