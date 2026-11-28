#!/bin/sh
# Runs once during `docker build`, with internet. At runtime the container is offline,
# so both embedding models are downloaded here into /opt/models.
# The Dockerfile runs this before copying the repo, so it cannot import project files:
# keep the model names the same as in store.py.
set -e

python - <<'EOF'
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

# running each model once makes sure it really loads, so a bad download fails the build
list(TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir="/opt/models").embed(["warm up"]))
list(SparseTextEmbedding("Qdrant/bm25", cache_dir="/opt/models").embed(["warm up"]))
list(TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir="/opt/models").rerank("warm up", ["warm up"]))
print("models saved to /opt/models")
EOF
