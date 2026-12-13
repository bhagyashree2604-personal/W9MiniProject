"""Compare dense vs hybrid+rerank retrieval on both MP2 question files.
Run from /voc/work/learner: python test_hybrid_questions.py
Requires hybrid_rerank_retrieve(query, chunks, candidate_k, final_k) in mp2_rag_starter.py.
"""
import csv
import json
import time
from pathlib import Path

import mp2_rag as rag

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
TOP_K = 7
CANDIDATE_K = 12


def load_questions():
    questions = []
    for filename in ("predefined_questions.jsonl", "learner_questions.jsonl"):
        path = DATA / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing question file: {path}")
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("question", "").startswith("Replace this"):
                raise ValueError(f"Unfilled question at {path}:{line_number}")
            item["question_file"] = filename
            questions.append(item)
    return questions


def get_source(chunk):
    return chunk.get("source", "")


def describe(results):
    return [(r.get("source", ""), r.get("section", "")) for r in results]


def main():
    questions = load_questions()
    docs = rag.load_corpus(rag.CORPUS_DIR)
    chunks = [chunk for doc in docs for chunk in rag.chunk_document(doc)]
    print(f"Loaded {len(questions)} questions and {len(chunks)} chunks")
    rows = []
    for item in questions:
        q = item["question"]
        expected = item.get("expected_source", "")
        start = time.perf_counter()
        dense = rag.retrieve(q, k=TOP_K)
        dense_ms = round((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        hybrid = rag.hybrid_rerank_retrieve(q, chunks, candidate_k=CANDIDATE_K, final_k=TOP_K)
        hybrid_ms = round((time.perf_counter() - start) * 1000)
        print(f"\n{item['id']}: {q}\nExpected source: {expected}")
        for name, results, elapsed in (("DENSE", dense, dense_ms), ("HYBRID+RERANK", hybrid, hybrid_ms)):
            hit = any(get_source(r) == expected for r in results)
            print(f"  {name}: source_hit={hit}, latency={elapsed}ms")
            for index, (source, section) in enumerate(describe(results), 1):
                print(f"    {index}. {source} | {section}")
            rows.append({
                "id": item["id"], "question_file": item["question_file"],
                "method": name, "expected_source": expected,
                "source_hit_top7": int(hit), "latency_ms": elapsed,
                "retrieved_sections": json.dumps(describe(results), ensure_ascii=False),
            })
    out = BASE / "mp2_hybrid_comparison.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved comparison: {out}")
    for method in ("DENSE", "HYBRID+RERANK"):
        subset = [r for r in rows if r["method"] == method]
        hits = sum(r["source_hit_top7"] for r in subset)
        mean_ms = round(sum(r["latency_ms"] for r in subset) / len(subset))
        print(f"{method}: source hits {hits}/{len(subset)}, mean retrieval latency {mean_ms}ms")
    print("Note: source hit checks whether the expected story appears anywhere in the top 7; this does not measure answer quality.")


if __name__ == "__main__":
    try:
        main()
    finally:
        client = getattr(rag, "qdrant", None)
        if client is not None:
            client.close()
