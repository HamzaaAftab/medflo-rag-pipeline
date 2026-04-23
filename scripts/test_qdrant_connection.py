"""Verify Qdrant Cloud connection."""

from app.core.config import get_settings

s = get_settings()
print(f"URL:        {s.qdrant_url}")
print(f"Collection: {s.qdrant_collection}")
has_key = bool(s.qdrant_api_key)
print(f"API Key:    {'SET (' + s.qdrant_api_key[:20] + '...)' if has_key else 'EMPTY'}")

from qdrant_client import QdrantClient

client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key if s.qdrant_api_key else None)
colls = client.get_collections()
print(f"\nConnected to Qdrant Cloud!")
print(f"Existing collections: {[c.name for c in colls.collections]}")
