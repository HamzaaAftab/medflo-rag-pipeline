"""
RAG retrieval chain -- the core query-answering pipeline.

When a user asks a question, this chain:

1. **Embeds** the question using the same dense + sparse models
   used during ingestion.  This ensures the query vector lives
   in the same vector space as the stored chunks.

2. **Hybrid-searches** Qdrant using both dense (semantic) and
   sparse (keyword) vectors.  Returns top-N candidates.

3. **Reranks** candidates using Cohere or NVIDIA reranker.
   The reranker is a cross-encoder -- it reads the FULL query
   AND each chunk together, producing a much more accurate
   relevance score than cosine similarity alone.

4. **Generates** a grounded answer using the LLM, with the
   top-K reranked chunks as context.  The prompt instructs
   the model to cite sources and say "I don't know" when the
   context doesn't support an answer.

Pipeline:
    Question ──→ Embed ──→ Search ──→ Rerank ──→ Generate ──→ Answer
"""

from __future__ import annotations

import structlog
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import Settings
from app.core.exceptions import RetrievalError
from app.schemas.query import QueryRequest, QueryResponse, RetrievedChunk
from app.vectorstore.qdrant_store import QdrantStore

logger = structlog.get_logger()

SYSTEM_PROMPT = """You are a clinical medical assistant. You answer questions ONLY based on the provided context from patient medical records.

RULES:
1. Answer based ONLY on the context provided. Never make up information.
2. If the context does not contain enough information, say "Based on the available records, I cannot find this information."
3. Always cite the source document and page number when stating facts.
4. For lab values, always include the exact value AND reference range when available.
5. For medications, include the dose and frequency.
6. Be concise but thorough. Use medical terminology appropriately.
7. If there are conflicting values across dates, mention both and note the dates.

CONTEXT FROM PATIENT RECORDS:
{context}"""


class RAGChain:
    """Orchestrates the full retrieval-augmented generation pipeline.

    Takes a user question, retrieves relevant chunks from Qdrant,
    reranks them, and generates a grounded answer with citations.
    """

    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel,
        dense_embedder: Embeddings,
        sparse_embedder,
        reranker,
        qdrant_store: QdrantStore,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._dense = dense_embedder
        self._sparse = sparse_embedder
        self._reranker = reranker
        self._store = qdrant_store

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute the full RAG chain for a user question.

        Args:
            request: QueryRequest with the user's question and optional filters.

        Returns:
            QueryResponse with the answer, sources, and metadata.
        """
        log = logger.bind(question=request.question[:80])
        log.info("rag_query_start")

        # Step 1: Embed the question
        dense_vector = self._dense.embed_query(request.question)

        sparse_vector = None
        try:
            raw_sparse = list(self._sparse.embed([request.question]))
            if raw_sparse:
                sparse_vector = {
                    "indices": raw_sparse[0].indices.tolist(),
                    "values": raw_sparse[0].values.tolist(),
                }
        except Exception as exc:
            log.warning("sparse_embed_failed", error=str(exc))

        # Step 2: Hybrid search in Qdrant
        search_limit = request.top_k * 4
        raw_results = self._store.hybrid_search(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            limit=search_limit,
            source_file=request.source_file,
        )

        if not raw_results:
            log.info("no_results_found")
            return QueryResponse(
                answer="No relevant information found in the medical records for this question.",
                sources=[],
                model_used=self._settings.llm_model,
                total_chunks_searched=0,
            )

        log.info("search_complete", candidates=len(raw_results))

        # Step 3: Rerank
        reranked = self._rerank(raw_results, request.question, request.top_k)
        log.info("rerank_complete", top_k=len(reranked))

        # Step 4: Generate answer
        answer = self._generate(reranked, request.question)
        log.info("generation_complete", answer_len=len(answer))

        sources = [
            RetrievedChunk(
                content=r["content"][:500],
                source_file=r["source_file"],
                page_number=r["page_number"],
                section_title=r["section_title"],
                chunk_type=r["chunk_type"],
                relevance_score=r.get("rerank_score", r.get("score", 0)),
            )
            for r in reranked
        ]

        return QueryResponse(
            answer=answer,
            sources=sources,
            model_used=self._settings.llm_model,
            total_chunks_searched=len(raw_results),
        )

    def _rerank(
        self,
        results: list[dict],
        question: str,
        top_k: int,
    ) -> list[dict]:
        """Rerank search results using a cross-encoder model.

        Cross-encoders are more accurate than bi-encoders (used in search)
        because they see the query AND document TOGETHER.  But they're
        slow -- that's why we search with bi-encoders first (fast, top 20),
        then rerank with cross-encoder (accurate, top 5).
        """
        if not self._reranker or not results:
            return results[:top_k]

        documents = [r["content"] for r in results]

        try:
            reranked = self._reranker.rerank(
                query=question,
                documents=documents,
                top_n=top_k,
            )

            reranked_results = []
            for item in reranked:
                idx = item["index"] if isinstance(item, dict) else item.index
                score = item["relevance_score"] if isinstance(item, dict) else item.relevance_score
                if idx < len(results):
                    result = results[idx].copy()
                    result["rerank_score"] = score
                    reranked_results.append(result)

            return reranked_results

        except Exception as exc:
            logger.warning("rerank_failed_using_original_order", error=str(exc))
            return results[:top_k]

    def _generate(self, context_chunks: list[dict], question: str) -> str:
        """Generate a grounded answer using the LLM with retrieved context.

        The context is formatted to show each chunk's source, page,
        and section, making it easy for the LLM to cite sources.
        Each chunk is capped at 800 chars to prevent context overflow.
        """
        context_parts = []
        for i, chunk in enumerate(context_chunks):
            source = chunk["source_file"]
            page = chunk["page_number"]
            section = chunk["section_title"] or "General"
            content = chunk["content"][:800]
            context_parts.append(
                f"[Source {i + 1}: {source}, Page {page}, Section: {section}]\n{content}"
            )

        context_text = "\n\n---\n\n".join(context_parts)
        system_msg = SYSTEM_PROMPT.format(context=context_text)

        try:
            response = self._llm.invoke([
                SystemMessage(content=system_msg),
                HumanMessage(content=question),
            ])
            return response.content
        except Exception as exc:
            raise RetrievalError(
                f"LLM generation failed: {exc}",
                detail={"question": question[:100]},
            ) from exc
