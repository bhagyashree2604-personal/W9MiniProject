"""MP2 · Mini-RAG — Starter Template
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters

openai = OpenAI()
#qdrant = QdrantClient(
 #   url=os.environ["QDRANT_URL"],
  #  api_key=os.environ.get("QDRANT_API_KEY"),
#)
QDRANT_PATH = "./qdrant_data"
qdrant = QdrantClient(path=QDRANT_PATH)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """
    Load all .txt documents from the corpus directory.

    Each document contains:
    - source: original filename
    - title: story title
    - text: complete document content
    """

    documents = []

    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {corpus_dir}"
        )

    for file_path in sorted(corpus_dir.glob("*.txt")):

        text = file_path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            print(f"Skipping empty file: {file_path.name}")
            continue

        lines = text.splitlines()

        title = lines[0].strip()

        document = {
            "source": file_path.name,
            "title": title,
            "text": text
        }

        documents.append(document)

    return documents

# ─── Step 2: Chunk each document ────────────────────────────────────────

def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Split a document into overlapping chunks.

    Preserve source, title, and section metadata.
    """

    text = doc["text"]
    paragraphs = [
        p.strip()
        for p in text.split("\n")
        if p.strip()
    ]

    chunks = []
    current_section = doc["title"]
    chunk_index = 0

    for paragraph in paragraphs:

        # Identify short section headings.
        if (
            len(paragraph) < 100
            and not paragraph.endswith((".", "!", "?", '"'))
        ):
            current_section = paragraph
            continue

        start = 0

        while start < len(paragraph):

            end = min(
                start + TARGET_CHUNK_SIZE,
                len(paragraph)
            )

            # Prefer splitting at a word boundary.
            if end < len(paragraph):
                space = paragraph.rfind(" ", start, end)

                if space > start:
                    end = space

            chunk_text = paragraph[start:end].strip()

            if chunk_text:

                chunks.append({
                    "source": doc["source"],
                    "title": doc["title"],
                    "section": current_section,
                    "chunk_id": chunk_index,
                    "text": chunk_text
                })

                chunk_index += 1

            if end >= len(paragraph):
                break

            next_start = end - CHUNK_OVERLAP

            start = max(start + 1, next_start)

    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).

    TODO:
      - Call openai.embeddings.create with EMBEDDING_MODEL and the texts
      - Extract the embedding vectors from the response
    """
    if not texts:
        return []
 
    response = openai.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
 
    embeddings = [
        item.embedding
        for item in sorted(
            response.data,
            key=lambda item: item.index
        )
    ]
 
    return embeddings

# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection.

    TODO:
      - Use qdrant.recreate_collection
      - VectorParams with EMBEDDING_DIM and Distance.COSINE
    """
    if qdrant.collection_exists(
        collection_name=COLLECTION_NAME
    ):

        qdrant.delete_collection(
            collection_name=COLLECTION_NAME
        )

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )

    print(
        f"Qdrant collection '{COLLECTION_NAME}' created."
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """
    Embed document chunks and store them in Qdrant.
    TODO:
      - Call embed_texts on the chunk texts
      - Build PointStruct objects (id=uuid, vector, payload=chunk dict)
      - qdrant.upsert
    Each point contains:
    - Embedding vector
    - Chunk text
    - Source metadata
    """

    if not chunks:
        print("No chunks available for ingestion.")
        return

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embed_texts(texts)

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "source": chunk["source"],
                "title": chunk["title"],
                "section": chunk["section"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"]
            }
        )

        points.append(point)

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(
        f"Successfully ingested {len(points)} chunks."
    )

# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """
    Retrieve the top-k most relevant chunks from Qdrant.

    Uses OpenAI embeddings and cosine similarity.
    TODO:
      - Embed the query
      - qdrant.search with the query vector, limit=k
      - Return list of chunk dicts (include score for citations)
    """

    query_vector = embed_texts([query])[0]

    search_result = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True
    )

    retrieved_chunks = []

    for point in search_result.points:

        payload = point.payload or {}

        retrieved_chunks.append({
            "source": payload.get("source", ""),
            "title": payload.get("title", ""),
            "section": payload.get("section", ""),
            "text": payload.get("text", ""),
            "score": point.score
        })

    return retrieved_chunks

# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""

UPDATED_SYSTEM_PROMPT = """
You are a retrieval-augmented assistant answering
questions about Sherlock Holmes stories.

STRICT GROUNDING RULES:

1. Use ONLY the provided retrieved excerpts.

2. Every factual statement must be supported
   by the retrieved context.

3. Do not introduce locations, dates, names,
   motivations, or events from outside knowledge.

4. Preserve exact factual details from the source,
   especially names, locations, and sequences of events.

5. Answer every part of the user's question.

6. For multi-step questions, explain the complete
   sequence of events supported by the context.

7. Cite the story title and section for each
   important factual claim.

8. If the retrieved excerpts do not contain enough
   information, explicitly acknowledge the limitation.

9. Before finalizing, check whether every factual
   statement is supported by the excerpts.
"""

def answer(question: str, k: int = 3) -> dict[str, Any]:
    """
    Generate a grounded answer using retrieved context.

   TODO:
      - Call retrieve(question, k=k)
      - Format the retrieved chunks into a context string
        (include "[Source: <title> — <section>]" before each)
      - Call openai.chat.completions.create with SYSTEM_PROMPT and the user message
      - Return dict with: question, answer, citations, latency_ms

    Returns:
    - question text
    - answer text
    - source citations
    - latency in milliseconds
    """

    start_time = time.perf_counter()

    # Step 1: Retrieve relevant chunks
    retrieved_chunks = retrieve(question, k=k)

    if not retrieved_chunks:
        return {
            "answer": "No relevant information was found.",
            "citations": [],
            "latency_ms": round(
                (time.perf_counter() - start_time) * 1000
            )
        }

    # Step 2: Build context
    context_parts = []

    for chunk in retrieved_chunks:

        context_parts.append(
            f"[Source: {chunk['title']} - "
            f"{chunk['section']}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # Step 3: Build user prompt
    user_prompt = f"""
Question:
{question}

Relevant excerpts:
{context}

Answer the question using only the excerpts above.
Include story title and section citations.
"""

    # Step 4: Generate answer
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": UPDATED_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    generated_answer = (
        response.choices[0].message.content or ""
    )

    # Step 5: Collect citations
    citations = []

    seen_sources = set()

    for chunk in retrieved_chunks:

        citation_key = (
            chunk["title"],
            chunk["section"]
        )

        if citation_key not in seen_sources:

            citations.append({
                "source": chunk["source"],
                "title": chunk["title"],
                "section": chunk["section"]
            })

            seen_sources.add(citation_key)

    # Step 6: Calculate latency
    latency_ms = round(
        (time.perf_counter() - start_time) * 1000
    )

    return {
        "question": question,
        "answer": generated_answer,
        "citations": citations,
        "latency_ms": latency_ms
    }

# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant.close()

# ─── Hybrid Retrieval + Reranking ──────────────────────
import re
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def bm25_retrieve(query, chunks, k=12):
    """
    Retrieve relevant chunks using BM25 keyword matching.
    """

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:k]:

        chunk = chunks[index].copy()

        chunk["bm25_score"] = float(scores[index])

        results.append(chunk)

    return results

def hybrid_retrieve(query, chunks, k=12):
    """
    Combine dense retrieval and BM25 retrieval.
    """

    dense_results = retrieve(query, k=k)

    keyword_results = bm25_retrieve(
        query,
        chunks,
        k=k
    )

    combined = {}

    for chunk in dense_results + keyword_results:

        key = (
            chunk["source"],
            chunk["section"],
            chunk["text"]
        )

        if key not in combined:
            combined[key] = chunk

    return list(combined.values())

from sentence_transformers import CrossEncoder
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def rerank_chunks(query, chunks, top_k=7):
    """
    Rerank retrieved chunks using a cross-encoder.
    """

    if not chunks:
        return []

    pairs = [
        (query, chunk["text"])
        for chunk in chunks
    ]

    scores = reranker.predict(pairs)

    ranked_chunks = []

    for chunk, score in zip(chunks, scores):

        result = chunk.copy()

        result["rerank_score"] = float(score)

        ranked_chunks.append(result)

    ranked_chunks.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return ranked_chunks[:top_k]

def hybrid_rerank_retrieve(
    query,
    chunks,
    candidate_k=12,
    final_k=7
):
    """
    Hybrid retrieval followed by cross-encoder reranking.
    """

    candidates = hybrid_retrieve(
        query,
        chunks,
        k=candidate_k
    )

    results = rerank_chunks(
        query,
        candidates,
        top_k=final_k
    )

    return results

