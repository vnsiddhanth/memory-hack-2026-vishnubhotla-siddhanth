"""Storage and search: the Qdrant connection, three local models and the one collection.

One collection holds two kinds of points, told apart by the "kind" field:
  person  - one profile, identified by person_id
  record  - one fact or interaction, linked to profiles through person_ids
No decisions about what to remember are made here (see memory.py).
"""
from __future__ import annotations

import os
import time

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
MODELS_DIR = os.environ.get("MODELS_DIR", "/opt/models")  # filled by build.sh
DENSE_MODEL = "BAAI/bge-small-en-v1.5"  # keep both names the same as in build.sh
DENSE_SIZE = 384                        # length of one dense vector from that model
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # also named in build.sh
COLLECTION = "memory"
FETCH = 20  # records pulled by hybrid search before reranking


class Store:
    def __init__(self, wait_seconds: float = 60) -> None:
        self.client = QdrantClient(url=QDRANT_URL, timeout=10)
        self._wait_for_qdrant(wait_seconds)
        # local_files_only: never try to download at runtime, the container is offline
        self.dense = TextEmbedding(DENSE_MODEL, cache_dir=MODELS_DIR, local_files_only=True)
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, cache_dir=MODELS_DIR, local_files_only=True)
        self.reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=MODELS_DIR, local_files_only=True)
        self.ensure_collection()

    def _wait_for_qdrant(self, seconds: float) -> None:
        """Compose starts both containers together, so Qdrant may not be listening yet."""
        deadline = time.time() + seconds
        while True:
            try:
                self.client.get_collections()
                return
            except Exception as e:
                if time.time() >= deadline:
                    raise RuntimeError(f"Qdrant not reachable at {QDRANT_URL}: {e}") from e
                time.sleep(1)

    def embed_dense(self, texts: list[str], query: bool = False) -> list[list[float]]:
        """Meaning vectors. Pass query=True when embedding a search query."""
        embed = self.dense.query_embed if query else self.dense.embed
        return [v.tolist() for v in embed(texts)]

    def embed_sparse(self, texts: list[str], query: bool = False) -> list[models.SparseVector]:
        """BM25 term vectors. Queries are weighted differently from stored text, so say which."""
        embed = self.sparse.query_embed if query else self.sparse.embed
        return [models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
                for v in embed(texts)]

    def ensure_collection(self) -> None:
        if self.client.collection_exists(COLLECTION):
            return
        try:
            self.client.create_collection(
                COLLECTION,
                vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
                # IDF modifier: Qdrant weighs rare words higher, which BM25 needs
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
        except Exception:
            # another process (a script next to the server) may have created it just now
            if not self.client.collection_exists(COLLECTION):
                raise

    def put(self, points: list[tuple[str, str, dict]]) -> None:
        """Insert or overwrite points given as (id, text to embed, payload)."""
        if not points:
            return
        texts = [text for _, text, _ in points]
        dense, sparse = self.embed_dense(texts), self.embed_sparse(texts)
        self.client.upsert(COLLECTION, wait=True, points=[
            models.PointStruct(id=pid, vector={"dense": d, "bm25": s}, payload=payload)
            for (pid, _, payload), d, s in zip(points, dense, sparse)])

    def snapshot(self) -> dict[str, list[dict]]:
        """Every point grouped by kind, read in one pass (for showing the whole memory)."""
        out: dict[str, list[dict]] = {"person": [], "record": [], "draft": [], "question": []}
        offset = None
        while True:
            points, offset = self.client.scroll(COLLECTION, limit=512, offset=offset,
                                                with_payload=True, with_vectors=False)
            for p in points:
                out.setdefault(p.payload["kind"], []).append({**p.payload, "id": p.id})
            if offset is None:
                return out

    def set_fields(self, ids: list[str], fields: dict) -> None:
        """Change some payload fields without re-embedding."""
        if ids:
            self.client.set_payload(COLLECTION, payload=fields, points=ids, wait=True)

    def all(self, kind: str) -> list[dict]:
        """Every point of one kind, as its payload plus "id"."""
        wanted = models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchValue(value=kind))])
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(COLLECTION, scroll_filter=wanted, limit=256, offset=offset,
                                                with_payload=True, with_vectors=False)
            out += [{**p.payload, "id": p.id} for p in points]
            if offset is None:
                return out

    def similarity(self, text: str, ids: list[str]) -> dict[str, float]:
        """Cosine similarity between `text` and each of the given points."""
        if not ids:
            return {}
        hits = self.client.query_points(
            COLLECTION, query=self.embed_dense([text], query=True)[0], using="dense", limit=len(ids),
            query_filter=models.Filter(must=[models.HasIdCondition(has_id=ids)])).points
        return {h.id: h.score for h in hits}

    def hybrid_search(self, text: str, statuses: tuple[str, ...], limit: int = FETCH) -> list[dict]:
        """Records matching `text` by meaning (dense) and by words (BM25), the two rankings
        merged with Reciprocal Rank Fusion."""
        wanted = models.Filter(must=[
            models.FieldCondition(key="kind", match=models.MatchValue(value="record")),
            models.FieldCondition(key="status", match=models.MatchAny(any=list(statuses)))])
        hits = self.client.query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(query=self.embed_dense([text], query=True)[0], using="dense",
                                filter=wanted, limit=limit),
                models.Prefetch(query=self.embed_sparse([text], query=True)[0], using="bm25",
                                filter=wanted, limit=limit)],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=True).points
        return [{**h.payload, "id": h.id} for h in hits]

    def rerank(self, query: str, records: list[dict], top: int) -> list[tuple[float, dict]]:
        """The local cross-encoder reads query and record together; best (score, record) first."""
        if not records:
            return []
        scores = self.reranker.rerank(query, [r["text"] for r in records])
        ranked = sorted(zip(scores, records), key=lambda pair: pair[0], reverse=True)
        return [(float(score), record) for score, record in ranked[:top]]

    def delete(self, ids: list[str]) -> None:
        """Remove points, vectors and payload included."""
        if ids:
            self.client.delete(COLLECTION, points_selector=models.PointIdsList(points=ids), wait=True)

    def reset(self) -> None:
        """Delete every collection (this Qdrant belongs to this service only), then start empty."""
        for c in self.client.get_collections().collections:
            self.client.delete_collection(c.name)
        self.ensure_collection()
