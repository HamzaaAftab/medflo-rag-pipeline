"""
Medical RAG Pipeline -- Streamlit UI

Run:  streamlit run streamlit_run.py
"""

import asyncio
import sys
import time
from pathlib import Path

import streamlit as st

# Ensure the project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402

setup_logging(json_output=False, log_level="INFO")

# ─────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical RAG Pipeline",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────
# Sidebar -- Config & Status
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Medical RAG Pipeline")
    st.caption("Production-grade healthcare RAG")

    st.divider()
    st.subheader("Configuration")

    settings = get_settings()

    st.markdown(f"**LLM:** `{settings.llm_provider}` / `{settings.llm_model}`")
    st.markdown(f"**Embeddings:** `{settings.embedding_provider}` / `{settings.dense_embedding_model}`")
    st.markdown(f"**Reranker:** `{settings.reranker_provider}` / `{settings.reranker_model}`")
    st.markdown(f"**Qdrant:** `{settings.qdrant_url[:50]}...`" if len(settings.qdrant_url) > 50 else f"**Qdrant:** `{settings.qdrant_url}`")

    # API Key status
    st.divider()
    st.subheader("API Keys")
    keys = {
        "NVIDIA": bool(settings.nvidia_api_key),
        "Cohere": bool(settings.cohere_api_key),
        "LlamaParse": bool(settings.llama_cloud_api_key),
        "Qdrant": bool(settings.qdrant_api_key),
    }
    for name, has_key in keys.items():
        st.markdown(f"{'✅' if has_key else '❌'} {name}")

    # Qdrant collection status
    st.divider()
    st.subheader("Vector Store")
    try:
        from app.vectorstore.qdrant_store import QdrantStore

        _store = QdrantStore(settings)
        _store.ensure_collection()
        info = _store.get_collection_info()
        st.metric("Documents Stored", info["points"])
        st.markdown(f"Collection: `{info['name']}` | Status: `{info['status']}`")
    except Exception as e:
        st.error(f"Qdrant connection failed: {e}")


# ─────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────
tab_ingest, tab_query, tab_collection = st.tabs([
    "📄 Ingest PDFs",
    "💬 Ask Questions",
    "📊 Collection Browser",
])


# =====================================================================
# TAB 1: Ingest PDFs
# =====================================================================
with tab_ingest:
    st.header("Ingest Medical PDFs")
    st.markdown("Upload a PDF to run the full pipeline: **Parse → GATE 1 → Chunk → GATE 2 → Embed → GATE 3 → Store**")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a patient medical record PDF",
    )

    if uploaded_file and st.button("Start Ingestion", type="primary", use_container_width=True):
        # Save to temp file
        import shutil
        import tempfile

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = Path(tmp.name)

        try:
            # ── Step 1: Parse ────────────────────────────────────────
            step1 = st.status("Step 1: Parsing PDF...", expanded=True)
            with step1:
                t0 = time.time()
                from app.ingestion.pdf_parser import PDFParser

                parser = PDFParser(settings)
                parsed_doc = asyncio.run(parser.parse(tmp_path))
                parsed_doc.source_file = uploaded_file.name
                parse_time = time.time() - t0

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Pages", parsed_doc.total_pages)
                col2.metric("Characters", f"{len(parsed_doc.full_text):,}")
                col3.metric("Tables Found", len(parsed_doc.all_tables))
                col4.metric("Parse Time", f"{parse_time:.1f}s")

                strategy = "LlamaParse" if settings.llama_cloud_api_key else "PyMuPDF"
                st.info(f"Parser used: **{strategy}**")

                with st.expander("Preview extracted text (first 1000 chars)"):
                    st.code(parsed_doc.full_text[:1000], language=None)

                if parsed_doc.all_tables:
                    with st.expander(f"Tables detected ({len(parsed_doc.all_tables)})"):
                        for i, table in enumerate(parsed_doc.all_tables[:5]):
                            st.markdown(f"**Table {i + 1}:**")
                            st.code(table[:500], language="markdown")

            # ── GATE 1 ──────────────────────────────────────────────
            gate1 = st.status("GATE 1: Validating parsed document...", expanded=True)
            with gate1:
                from app.ingestion.validators import (
                    validate_chunks,
                    validate_embeddings,
                    validate_parsed_document,
                    count_tokens,
                )

                failures = validate_parsed_document(parsed_doc)
                if failures:
                    st.error(f"GATE 1 FAILED: {'; '.join(failures)}")
                    gate1.update(label="GATE 1: FAILED", state="error")
                    st.stop()
                else:
                    st.success("GATE 1 PASSED -- Document is valid")
                    gate1.update(label="GATE 1: PASSED", state="complete")

            # ── Step 2: Chunk ────────────────────────────────────────
            step2 = st.status("Step 2: Chunking document...", expanded=True)
            with step2:
                t0 = time.time()
                from app.ingestion.chunker import MedicalChunker

                chunker = MedicalChunker(settings)
                chunks = chunker.chunk(parsed_doc)
                chunk_time = time.time() - t0

                text_count = sum(1 for c in chunks if c.metadata.chunk_type.value == "text")
                table_count = sum(1 for c in chunks if c.metadata.chunk_type.value == "table")
                total_tokens = sum(count_tokens(c.content) for c in chunks)

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Chunks", len(chunks))
                col2.metric("Text Chunks", text_count)
                col3.metric("Table Chunks", table_count)
                col4.metric("Total Tokens", f"{total_tokens:,}")

                with st.expander("All chunks detail"):
                    for i, c in enumerate(chunks):
                        tokens = count_tokens(c.content)
                        ctype = c.metadata.chunk_type.value.upper()
                        section = c.metadata.section_title or "(root)"
                        st.markdown(f"**Chunk {i}** [{ctype}] | {tokens} tokens | Page {c.metadata.page_number} | _{section}_")
                        st.code(c.content[:300], language=None)
                        st.divider()

            # ── GATE 2 ──────────────────────────────────────────────
            gate2 = st.status("GATE 2: Validating chunks...", expanded=True)
            with gate2:
                failures = validate_chunks(chunks, uploaded_file.name)
                if failures:
                    st.warning(f"GATE 2 WARNINGS ({len(failures)}):")
                    for f in failures:
                        st.markdown(f"- {f}")
                    gate2.update(label=f"GATE 2: PASSED with {len(failures)} warnings", state="complete")
                else:
                    st.success("GATE 2 PASSED -- All chunks valid")
                    gate2.update(label="GATE 2: PASSED", state="complete")

            # ── Step 3: Embed ────────────────────────────────────────
            step3 = st.status("Step 3: Generating embeddings (Dense + Sparse)...", expanded=True)
            with step3:
                t0 = time.time()
                from app.ingestion.embedder import MultiVectorEmbedder
                from app.models.embedding_factory import (
                    create_dense_embedder,
                    create_sparse_embedder,
                )

                dense_emb = create_dense_embedder(settings)
                sparse_emb = create_sparse_embedder()

                embedder = MultiVectorEmbedder(
                    settings=settings,
                    dense_embedder=dense_emb,
                    sparse_embedder=sparse_emb,
                )
                embedding_result = embedder.embed(chunks, source_file=uploaded_file.name)
                embed_time = time.time() - t0

                col1, col2, col3 = st.columns(3)
                col1.metric("Embeddings Generated", embedding_result.total_chunks)
                col2.metric("Dense Dimension", embedding_result.dense_dim)
                col3.metric("Embed Time", f"{embed_time:.1f}s")

                st.info(f"Dense model: `{settings.dense_embedding_model}`")

            # ── GATE 3 ──────────────────────────────────────────────
            gate3 = st.status("GATE 3: Validating embeddings...", expanded=True)
            with gate3:
                failures = validate_embeddings(embedding_result, settings.dense_embedding_dim)
                if failures:
                    st.error(f"GATE 3 FAILED: {'; '.join(failures)}")
                    gate3.update(label="GATE 3: FAILED", state="error")
                    st.stop()
                else:
                    st.success("GATE 3 PASSED -- All embeddings valid")
                    gate3.update(label="GATE 3: PASSED", state="complete")

            # ── Step 4: Store in Qdrant ──────────────────────────────
            step4 = st.status("Step 4: Storing in Qdrant...", expanded=True)
            with step4:
                t0 = time.time()
                from app.vectorstore.qdrant_store import QdrantStore

                store = QdrantStore(settings)
                store.ensure_collection()
                points = store.upsert(embedding_result)
                store_time = time.time() - t0

                col1, col2 = st.columns(2)
                col1.metric("Points Stored", points)
                col2.metric("Store Time", f"{store_time:.1f}s")

                info = store.get_collection_info()
                st.success(f"Collection `{info['name']}` now has **{info['points']}** total points")
                step4.update(label="Step 4: Stored in Qdrant", state="complete")

            # ── Final Summary ────────────────────────────────────────
            st.divider()
            total_time = parse_time + chunk_time + embed_time + store_time
            st.success(f"**Ingestion complete!** {uploaded_file.name} processed in {total_time:.1f}s")

            summary_cols = st.columns(6)
            summary_cols[0].metric("Pages", parsed_doc.total_pages)
            summary_cols[1].metric("Chunks", len(chunks))
            summary_cols[2].metric("Tokens", f"{total_tokens:,}")
            summary_cols[3].metric("Points", points)
            summary_cols[4].metric("Tables", table_count)
            summary_cols[5].metric("Time", f"{total_time:.1f}s")

        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")
            import traceback
            st.code(traceback.format_exc(), language="python")
        finally:
            tmp_path.unlink(missing_ok=True)


# =====================================================================
# TAB 2: Ask Questions
# =====================================================================
with tab_query:
    st.header("Ask Questions About Patient Records")
    st.markdown("Enter a question and the RAG pipeline will search, rerank, and generate an answer with sources.")

    col_q, col_opts = st.columns([3, 1])
    with col_q:
        question = st.text_area(
            "Your question:",
            placeholder="e.g., What medications is the patient currently taking?",
            height=80,
        )
    with col_opts:
        top_k = st.slider("Top K results", 1, 20, 5)
        source_filter = st.text_input(
            "Filter by file (optional)",
            placeholder="e.g., patient_report.pdf",
        )

    if question and st.button("Search & Answer", type="primary", use_container_width=True):
        try:
            from app.models.embedding_factory import (
                create_dense_embedder,
                create_sparse_embedder,
            )
            from app.models.llm_factory import create_llm
            from app.models.reranker_factory import create_reranker
            from app.retrieval.chain import RAGChain
            from app.schemas.query import QueryRequest
            from app.vectorstore.qdrant_store import QdrantStore

            store = QdrantStore(settings)
            store.ensure_collection()

            # Check if collection has data
            info = store.get_collection_info()
            if info["points"] == 0:
                st.warning("No documents ingested yet. Please upload PDFs in the **Ingest PDFs** tab first.")
                st.stop()

            # ── Step 1: Embed Query ──────────────────────────────────
            with st.status("Step 1: Embedding your question...", expanded=False) as s1:
                t0 = time.time()
                dense_emb = create_dense_embedder(settings)
                sparse_emb = create_sparse_embedder()

                dense_vector = dense_emb.embed_query(question)

                sparse_vector = None
                try:
                    raw_sparse = list(sparse_emb.embed([question]))
                    if raw_sparse:
                        sparse_vector = {
                            "indices": raw_sparse[0].indices.tolist(),
                            "values": raw_sparse[0].values.tolist(),
                        }
                except Exception:
                    pass

                embed_time = time.time() - t0
                s1.update(label=f"Step 1: Query embedded ({embed_time:.1f}s)", state="complete")

            # ── Step 2: Hybrid Search ────────────────────────────────
            with st.status("Step 2: Hybrid search in Qdrant...", expanded=False) as s2:
                t0 = time.time()
                search_limit = top_k * 4
                raw_results = store.hybrid_search(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=search_limit,
                    source_file=source_filter if source_filter else None,
                )
                search_time = time.time() - t0
                s2.update(
                    label=f"Step 2: Found {len(raw_results)} candidates ({search_time:.1f}s)",
                    state="complete",
                )

            if not raw_results:
                st.warning("No relevant documents found for your question.")
                st.stop()

            # ── Step 3: Rerank ───────────────────────────────────────
            with st.status("Step 3: Reranking with Cohere...", expanded=False) as s3:
                t0 = time.time()
                try:
                    reranker = create_reranker(settings)
                    documents = [r["content"] for r in raw_results]
                    reranked_raw = reranker.rerank(
                        query=question, documents=documents, top_n=top_k,
                    )
                    reranked = []
                    for item in reranked_raw:
                        idx = item["index"] if isinstance(item, dict) else item.index
                        score = item["relevance_score"] if isinstance(item, dict) else item.relevance_score
                        if idx < len(raw_results):
                            result = raw_results[idx].copy()
                            result["rerank_score"] = score
                            reranked.append(result)
                    rerank_time = time.time() - t0
                    s3.update(
                        label=f"Step 3: Reranked to top {len(reranked)} ({rerank_time:.1f}s)",
                        state="complete",
                    )
                except Exception as e:
                    reranked = raw_results[:top_k]
                    for r in reranked:
                        r["rerank_score"] = r.get("score", 0)
                    rerank_time = time.time() - t0
                    s3.update(
                        label=f"Step 3: Rerank failed, using search order ({rerank_time:.1f}s)",
                        state="error",
                    )

            # ── Step 4: Generate Answer (STREAMING) ─────────────────
            st.divider()
            st.subheader("Answer")

            # Build context for the LLM
            from langchain_core.messages import HumanMessage, SystemMessage

            context_parts = []
            for ci, chunk in enumerate(reranked):
                src = chunk.get("source_file", "unknown")
                pg = chunk.get("page_number", 0)
                sec = chunk.get("section_title", "") or "General"
                ctx = chunk.get("content", "")[:800]
                context_parts.append(
                    f"[Source {ci + 1}: {src}, Page {pg}, Section: {sec}]\n{ctx}"
                )
            context_text = "\n\n---\n\n".join(context_parts)

            sys_prompt = (
                "You are a clinical medical assistant. Answer questions ONLY based on the provided context.\n"
                "Rules: 1) Only use provided context. 2) Cite source and page. 3) Include exact lab values with ranges. "
                "4) Include medication doses. 5) Say 'I cannot find this' if not in context.\n\n"
                f"CONTEXT:\n{context_text}"
            )

            llm = create_llm(settings)
            t0 = time.time()

            answer_placeholder = st.empty()
            full_answer = ""

            try:
                for token_chunk in llm.stream([
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=question),
                ]):
                    full_answer += token_chunk.content
                    answer_placeholder.markdown(full_answer + "▌")

                answer_placeholder.markdown(full_answer)
            except Exception as llm_exc:
                st.error(f"LLM error: {llm_exc}")
                full_answer = f"Error: {llm_exc}"

            gen_time = time.time() - t0

            total_time = embed_time + search_time + rerank_time + gen_time
            st.caption(f"Model: `{settings.llm_model}` | Time: {total_time:.1f}s | Candidates: {len(raw_results)} | Sources: {len(reranked)}")

            # ── Display Sources ──────────────────────────────────────
            st.divider()
            st.subheader("Retrieved Context (Sources)")
            st.markdown(f"Showing top **{len(reranked)}** chunks after reranking from **{len(raw_results)}** candidates.")

            for i, chunk in enumerate(reranked):
                score = chunk.get("rerank_score", chunk.get("score", 0))
                ctype = chunk.get("chunk_type", "text").upper()
                source = chunk.get("source_file", "unknown")
                page = chunk.get("page_number", 0)
                section = chunk.get("section_title", "") or "General"

                with st.expander(
                    f"Source {i + 1}: [{ctype}] {source} (Page {page}) -- Score: {score:.4f} -- {section}",
                    expanded=(i == 0),
                ):
                    st.markdown(f"**File:** `{source}` | **Page:** {page} | **Section:** _{section}_ | **Type:** {ctype}")
                    st.markdown(f"**Relevance Score:** `{score:.4f}`")
                    st.divider()
                    content = chunk.get("content", "")
                    if "|" in content and "---" in content:
                        st.markdown(content)
                    else:
                        st.text(content)

        except Exception as exc:
            st.error(f"Query failed: {exc}")
            import traceback
            st.code(traceback.format_exc(), language="python")


# =====================================================================
# TAB 3: Collection Browser
# =====================================================================
with tab_collection:
    st.header("Qdrant Collection Browser")

    try:
        from app.vectorstore.qdrant_store import QdrantStore

        store = QdrantStore(settings)
        store.ensure_collection()
        info = store.get_collection_info()

        col1, col2 = st.columns(2)
        col1.metric("Total Points", info["points"])
        col2.metric("Status", info["status"])

        if info["points"] > 0:
            st.subheader("Browse stored chunks")
            try:
                from qdrant_client import QdrantClient

                client = QdrantClient(
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key if settings.qdrant_api_key else None,
                )

                # Scroll through points
                scroll_limit = st.slider("Points to display", 5, 50, 10, key="scroll_limit")
                points, _next = client.scroll(
                    collection_name=settings.qdrant_collection,
                    limit=scroll_limit,
                    with_payload=True,
                    with_vectors=False,
                )

                # Group by source file
                files = {}
                for p in points:
                    src = p.payload.get("source_file", "unknown")
                    if src not in files:
                        files[src] = []
                    files[src].append(p)

                for src, file_points in files.items():
                    with st.expander(f"**{src}** -- {len(file_points)} chunks", expanded=True):
                        for p in file_points:
                            payload = p.payload
                            ctype = payload.get("chunk_type", "text").upper()
                            section = payload.get("section_title", "") or "General"
                            page = payload.get("page_number", 0)
                            tokens = payload.get("token_count", 0)

                            st.markdown(
                                f"**[{ctype}]** Page {page} | {tokens} tokens | _{section}_"
                            )
                            content = payload.get("content", "")[:400]
                            if "|" in content and "---" in content:
                                st.markdown(content)
                            else:
                                st.code(content, language=None)
                            st.divider()

            except Exception as e:
                st.error(f"Failed to browse collection: {e}")

        # Danger zone
        st.divider()
        st.subheader("Danger Zone")
        if st.button("Delete Collection", type="secondary"):
            if st.checkbox("I confirm I want to delete all data"):
                store.delete_collection()
                st.success("Collection deleted. Refresh the page.")
                st.rerun()

    except Exception as e:
        st.error(f"Error: {e}")
