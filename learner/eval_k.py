"""Controlled retrieval-depth evaluation across k = 3, 5, and 7."""
from __future__ import annotations

import json
from pathlib import Path

from mp2_rag import DATA_DIR, answer, qdrant


def load_questions() -> list[dict]:
    """Load both predefined and learner question sets."""
    questions = []
    for filename in ("predefined_questions.jsonl", "learner_questions.jsonl"):
        path = DATA_DIR / filename
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    questions.append(json.loads(line))
    return questions


def run_eval(k_values: tuple[int, ...] = (3, 5, 7)) -> None:
    questions = load_questions()
    summary_rows = []

    for k in k_values:
        print(f"\n{'=' * 60}\nRunning 5-question evaluation with k={k}\n{'=' * 60}")
        source_hits = 0
        facts_hit_total = 0
        facts_possible_total = 0
        latencies = []

        for q in questions:
            result = answer(q["question"], k=k)
            cited_sources = {cit["source"] for cit in result["citations"]}
            source_hit = q["expected_source"] in cited_sources

            ans_lower = result["answer"].lower()
            expected_facts = q.get("expected_facts", [])
            facts_hit = sum(1 for fact in expected_facts if fact.lower() in ans_lower)
            latency_ms = result.get("latency_ms", 0)

            source_hits += int(source_hit)
            facts_hit_total += facts_hit
            facts_possible_total += len(expected_facts)
            latencies.append(latency_ms)

            verdict = "✓" if source_hit else "✗"
            print(f"  {verdict} {q['id']} (k={k})")
            print(f"      Cited: {', '.join(sorted(cited_sources))}")
            print(f"      Facts matched: {facts_hit}/{len(expected_facts)}")
            print(f"      Latency: {latency_ms}ms")
            print(f"      Answer: {result['answer']}\n")

        mean_latency = round(sum(latencies) / len(latencies)) if latencies else 0
        summary_rows.append((k, source_hits, len(questions), facts_hit_total, facts_possible_total, mean_latency))

    print("\n" + "=" * 60)
    print("SUMMARY TABLE (for mp2_reflection.md)")
    print("=" * 60)
    print("| Retrieval depth | Source-match | Facts matched | Mean latency |")
    print("|---|---:|---:|---:|")
    for k, s_hit, s_tot, f_hit, f_tot, avg_ms in summary_rows:
        print(f"| `k={k}` | {s_hit}/{s_tot} | {f_hit}/{f_tot} | {avg_ms} ms |")


if __name__ == "__main__":
    try:
        run_eval((3, 5, 7))
    finally:
        qdrant.close()