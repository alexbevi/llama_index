"""
Integration tests for MongoDB auto-embedding (Voyage) vector search.

These tests exercise the server-side embedding path: nodes are inserted with raw
text in the embedding field, queries pass a raw string, and MongoDB (via mongot)
generates embeddings on both sides using the Voyage model bound to the index.

Gated on COMMUNITY_WITH_SEARCH because auto-embed-capable search deployments are
required and not available in most CI environments.
"""

import os
from time import sleep
from typing import List

import pytest
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
from pymongo import AsyncMongoClient, MongoClient

COMMUNITY_WITH_SEARCH = os.environ.get("COMMUNITY_WITH_SEARCH", "")
pytestmark = pytest.mark.skipif(
    COMMUNITY_WITH_SEARCH == "",
    reason="Only run when COMMUNITY_WITH_SEARCH is set",
)

MONGODB_URI = os.environ.get("MONGODB_URI")
DB_NAME = os.environ.get("MONGODB_DATABASE", "llama_index_test_db")
COLLECTION_NAME = os.environ.get(
    "MONGODB_AUTOEMBED_COLLECTION", "llama_index_test_autoembed"
)
VECTOR_INDEX_NAME = os.environ.get(
    "MONGODB_AUTOEMBED_INDEX", "auto_embed_vector_index"
)
AUTO_EMBEDDING_MODEL = os.environ.get(
    "MONGODB_AUTOEMBED_MODEL", "voyage-4"
)


SAMPLE_TEXTS: List[str] = [
    "A ham sandwich is a simple lunch, two slices of bread with ham between them.",
    "Rocket launches require a lot of preparation, including fueling and safety checks.",
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    "Machine learning models learn patterns from data to make predictions.",
    "Photosynthesis is the process by which plants convert sunlight into energy.",
]


@pytest.fixture()
def sync_client() -> MongoClient:
    if MONGODB_URI is None:
        pytest.skip("Requires MONGODB_URI in os.environ")
    return MongoClient(MONGODB_URI)


@pytest.fixture()
def async_client() -> AsyncMongoClient:
    if MONGODB_URI is None:
        pytest.skip("Requires MONGODB_URI in os.environ")
    return AsyncMongoClient(MONGODB_URI)


@pytest.fixture()
def autoembed_store(
    sync_client: MongoClient, async_client: AsyncMongoClient
) -> MongoDBAtlasVectorSearch:
    store = MongoDBAtlasVectorSearch(
        mongodb_client=sync_client,
        async_mongodb_client=async_client,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        vector_index_name=VECTOR_INDEX_NAME,
        auto_embedding_model=AUTO_EMBEDDING_MODEL,
    )
    store._collection.delete_many({})
    try:
        store.create_vector_search_index(
            dimensions=-1, path=store._text_key, similarity=None
        )
    except Exception:
        # Index may already exist from a previous run.
        pass
    return store


def _make_nodes(texts: List[str]) -> List[TextNode]:
    return [TextNode(text=t, id_=f"node-{i}") for i, t in enumerate(texts)]


def test_autoembed_add_stores_raw_text_in_embedding_field(
    autoembed_store: MongoDBAtlasVectorSearch,
) -> None:
    """In auto-embed mode, the indexed field must hold raw text, not a vector."""
    nodes = _make_nodes(SAMPLE_TEXTS[:1])
    autoembed_store.add(nodes)

    doc = autoembed_store._collection.find_one({"_id": "node-0"})
    assert doc is not None
    assert doc[autoembed_store._embedding_key] == SAMPLE_TEXTS[0]
    assert doc[autoembed_store._text_key] == SAMPLE_TEXTS[0]


def test_autoembed_query_by_query_str(
    autoembed_store: MongoDBAtlasVectorSearch,
) -> None:
    """Default-mode queries must use query_str and return semantically similar nodes."""
    nodes = _make_nodes(SAMPLE_TEXTS)
    autoembed_store.add(nodes)

    # Allow mongot time to index.
    top_node = None
    for _ in range(20):
        result = autoembed_store.query(
            VectorStoreQuery(query_str="What is on bread?", similarity_top_k=2),
        )
        if result.nodes and len(result.nodes) >= 1:
            top_node = result.nodes[0]
            break
        sleep(3)

    assert top_node is not None, "auto-embed query returned no results after indexing window"
    assert "sandwich" in top_node.text.lower() or "ham" in top_node.text.lower()


def test_autoembed_query_requires_query_str(
    autoembed_store: MongoDBAtlasVectorSearch,
) -> None:
    """Without query_str, DEFAULT mode must fail fast in auto-embed configuration."""
    with pytest.raises(ValueError, match="query_str"):
        autoembed_store.query(
            VectorStoreQuery(query_embedding=[0.0, 0.0], similarity_top_k=1)
        )
