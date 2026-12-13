# Sherlock Holmes RAG Application | Week 9 Mini-Project 2

## 1. Project overview

This project implements a small retrieval-augmented generation (RAG) application over five supplied Sherlock Holmes story summaries. It uses **OpenAI and Qdrant directly**, without LangChain or LlamaIndex. The pipeline loads the corpus, chunks the stories while retaining story/section metadata, embeds passages, stores vectors in local Qdrant, retrieves relevant context, and asks GPT-4o-mini to answer with source citations.

**Pipeline:** `corpus/*.txt` → chunks → OpenAI embeddings → Qdrant → dense retrieval → GPT-4o-mini → answer with story and section citations.

Pipeline:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

The seven core functions are `load_corpus`, `chunk_document`, `embed_texts`, `setup_collection`, `ingest_chunks`, `retrieve`, and `answer`.

## 2. Python and dependency requirements

- Python **3.10** (used in the Vocareum environment; a compatible Python 3.10+ installation is recommended).
- OpenAI API access for `text-embedding-3-small` and `gpt-4o-mini`.
- Dependencies listed in `requirements.txt`, including the OpenAI SDK, `qdrant-client`, and environment configuration support.
- Optional stretch experiment: BM25 (`rank-bm25`) and a cross-encoder (`sentence-transformers`). These may download model weights on first use.

From the project root, create and activate an environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the optional packages are commented out in `requirements.txt`, uncomment and reinstall them before running the hybrid test. Alternatively:

```bash
python -m pip install rank-bm25 sentence-transformers
```

**Vocareum note:** Use the same `python` interpreter for installing dependencies and running scripts. Check with `which python` and `python -m pip show openai` if imports fail.

## 3. OpenAI environment configuration

Copy the supplied template and edit your local copy:

```bash
cp .env.example .env
```

Set your OpenAI key using the variable name expected by the starter script, typically:

```dotenv
OPENAI_API_KEY=your_key_here
```

Check `.env.example` and the configuration code in `mp2_rag.py` for any additional settings. **Never commit `.env`, API keys, or credentials.** Keep `.env.example` in the repository with placeholders only.

## 4. Qdrant local storage setup

This project uses Qdrant's **local persistent storage** rather than requiring a separately hosted Qdrant server. The working project uses a `qdrant_data/` directory. Ensure the client configuration in `mp2_rag.py` points to that location (and that the directory is writable).

- The collection is named `mp2_sherlock`.
- OpenAI `text-embedding-3-small` embeddings use 1,536 dimensions by default.
- Vector search uses cosine similarity.
- `qdrant_data/` is ignored by Git because it can be rebuilt by ingestion.
- Do not run multiple processes against the same local Qdrant storage directory simultaneously; close the client after use.
- **Re-ingestion may recreate the collection and delete previously stored vectors.**

## 5. Ingest the corpus

The five story summaries are in `corpus/`. Run:

```bash
python mp2_rag.py ingest
```

In the recorded run, ingestion loaded **5 documents**, produced **91 chunks**, and successfully uploaded all 91 chunks to the `mp2_sherlock` collection. Chunk counts depend on the current chunking implementation and source files.

## 6. Ask interactive questions

After ingestion:

```bash
python mp2_rag.py ask
```

Example questions:

- Who was the assistant working at Jabez Wilson's pawnshop, and what was his real identity?
- How did the blue carbuncle end up inside a Christmas goose?
- What happened to James Ryder ten years later?
- Who stole the blue carbuncle from the Countess of Morcar?

The application retrieves supporting passages and generates an answer with story/section citations. Review the citations and the claims: a correct source label alone does not prove every sentence is grounded.

## 7. Validate the five questions

The question sets are:

- `data/predefined_questions.jsonl`: two supplied questions.
- `data/learner_questions.jsonl`: three learner-authored questions.

Run:

```bash
python mp2_rag.py validate
```

Save reproducible evidence:

```bash
python mp2_rag.py validate > mp2_validation.txt 2>&1
```

In the **initial** recorded validation, all **5/5** questions cited the expected story, while the automated validator matched **5/22** expected facts. The latter is not a reliable stand-alone measure of semantic correctness; manual inspection found both paraphrases and genuinely missing or unsupported details. See `mp2_reflection.md` and the saved validation output. Re-run validation after final code changes.

## 8. Controlled retrieval-depth experiment (`k=3, 5, 7`)

To measure how retrieval depth affects completeness and latency without modifying the provided validation harness, run the controlled evaluation across all five questions:

```bash
python eval_k.py > mp2_k_comparison.txt
```

## 9. Optional hybrid + rerank experiment

The optional extension combines:

1. Dense candidate retrieval using OpenAI embeddings and Qdrant.
2. BM25 keyword candidate retrieval over the same chunks.
3. Candidate deduplication and cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

Once optional dependencies are installed and the hybrid functions are available in `mp2_rag.py`, run:

```bash
python test_hybrid_questions.py
```

The comparison uses all five questions, seven final chunks per method, and records retrieved story/section labels and retrieval latency. It writes `mp2_hybrid_comparison.csv`; `mp2_hybrid_results.txt` holds the console output. This is a **retrieval-only** comparison, not a controlled comparison of generated answers.

## 10. Summary of experimental findings

### Retrieval Depth Comparison (`k=3` vs. `k=5` vs. `k=7`)

| Retrieval depth | Source-match | Facts matched | Mean latency |
|---|---:|---:|---:|
| `k=3` | 5/5 | 11/20 | 2943 ms |
| `k=5` | 5/5 | 14/20 | 3005 ms |
| `k=7` | 5/5 | 14/20 | 3218 ms |

Increasing `k` from `3` to `5` lifted automated fact matches from **11/20 (55%)** to **14/20 (70%)** with only **62 ms** of added mean latency. Expanding further to `k=7` recovered deeper multi-hop details (such as John Clay's real identity in Q1 and Ryder's confession in Q3) while keeping the substring match count at `14/20`.

### Dense vs. Hybrid + Rerank Comparison (`k=7`)

| Metric | Dense retrieval | Hybrid + rerank |
|---|---:|---:|
| Expected story found in top 7 | 5/5 | 5/5 |
| Mean retrieval latency | 482 ms | 812 ms |

Hybrid + rerank added **330 ms** mean retrieval time (approximately **68.5%** more) without improving story-level source matching. For the Blue Carbuncle question, dense retrieval included the important **James Ryder Confesses** section in the top seven; hybrid + rerank did not. Both methods found relevant sections for the other questions, but section presence alone does not establish answer completeness.

**Takeaway:** For this small narrative corpus, dense retrieval was the faster baseline and found the correct story for all five questions, with `k=5` offering the strongest trade-off between answer completeness and end-to-end latency. See `mp2_reflection.md` for full interpretation and limitations.

## Repository contents

```text
mp2_rag.py                     # Completed core pipeline + hybrid/rerank helpers
mp2_reflection.md              # Four required reflection sections + experiments
mp2_validation.txt             # Saved k=3 validation evidence
eval_k.py                      # Controlled k=3, 5, 7 evaluation script
mp2_k_comparison.txt           # Saved k=3, 5, 7 evaluation output
requirements.txt               # Dependencies
.env.example                   # Safe configuration template
.gitignore                     # Excludes credentials, caches, local vector DB
corpus/                        # Five Sherlock Holmes summaries
data/predefined_questions.jsonl
data/learner_questions.jsonl
test_hybrid_questions.py       # Optional retrieval comparison
mp2_hybrid_comparison.csv      # Optional comparison results
mp2_hybrid_results.txt         # Saved hybrid comparison output
```
