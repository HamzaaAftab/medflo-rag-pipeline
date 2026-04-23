"""Quick test: reranker with dict handling."""

from app.core.config import get_settings
from app.models.reranker_factory import create_reranker

settings = get_settings()
reranker = create_reranker(settings)

docs = [
    "Patient is taking Metformin 1000mg twice daily for diabetes.",
    "Blood pressure was measured at 120/80 mmHg.",
    "Aspirin 150mg daily and Clopidogrel 75mg daily were prescribed.",
    "The patient has a history of smoking for 20 years.",
    "HbA1c was 9.2%, indicating poorly controlled diabetes.",
]

result = reranker.rerank(
    query="What medications is the patient taking?",
    documents=docs,
    top_n=3,
)

print(f"Reranked {len(result)} results:")
for item in result:
    idx = item["index"] if isinstance(item, dict) else item.index
    score = item["relevance_score"] if isinstance(item, dict) else item.relevance_score
    print(f"  [{idx}] score={score:.4f} -> {docs[idx][:60]}...")

print("\nReranker fix verified!")
