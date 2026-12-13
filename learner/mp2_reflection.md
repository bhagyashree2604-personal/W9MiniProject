# MP2 Reflection

## What worked

I built a RAG pipeline directly with Python, OpenAI (`text-embedding-3-small` and `gpt-4o-mini`), and Qdrant, without LangChain or LlamaIndex. It loaded all five Sherlock Holmes story summaries, created 91 chunks, and successfully ingested them into the `mp2_sherlock` collection. Keeping the story filename, title, and section with each chunk made the generated citations traceable.

In validation, all five questions cited their expected story (5/5 source matches). This showed that dense retrieval reliably identified the relevant story for this small corpus, although it did not establish that every answer was complete or fully supported.

## What didn't work

The initial automated validator matched only 5 of 22 expected facts, despite 5/5 correct story matches. After refining `expected_facts` in `learner_questions.jsonl` from full sentences to atomic key phrases, the `k=3` validation run matched **11 of 20** expected facts (`5/11` predefined and `6/9` learner), confirming that full-sentence substring matching had masked partial recall while multi-section details on Q1 (`1/5`), Q4 (`2/3`), and Q5 (`1/3`) were still omitted at `k=3`. Manual review also revealed genuine gaps in earlier runs, including omitting Victor Hatherley's attempted murder and loss of his thumb, and introducing an unsupported destination in one answer about Irene Adler.

This showed that correct source citations do not automatically guarantee claim-level factual grounding. It also showed that multi-part narrative questions require retrieving passages from several sections.

## What I'd change

With another five hours, I would add claim-level verification: check each generated factual statement against retrieved excerpts and remove or qualify unsupported details. I would also improve multi-part question handling by explicitly checking whether the answer covers the cause, sequence of events, and outcome where relevant.

Based on my controlled retrieval-depth evaluation across `k=3`, `k=5`, and `k=7`, I would also raise the default retrieval depth from `k=3` to `k=5` (with a post-retrieval deduplication or reranking step if expanding further to `k=7`) so multi-part answers capture all relevant story sections without diluting prompt focus.

## One surprise

I was surprised that 100% story-level source matching coexisted with only 11/20 automated fact matches at `k=3`—and that increasing `k` from `5` to `7` did not monotonically improve the automated fact score (`14/20` at both `k=5` and `k=7`), because a larger context window shifted which detail the model emphasized in Q4 (highlighting the press kill-mechanism rather than the word "counterfeit"). The experiment taught me to distinguish story retrieval, section relevance, answer completeness, and factual faithfulness rather than treating a correct citation as proof of a complete answer.

## Retrieval Depth Experiment: k=3, k=5, and k=7

I ran a controlled evaluation across all five questions (the two predefined questions and three learner-authored questions) using the same `gpt-4o-mini` model, system prompt, and Qdrant collection while varying `k` across `3`, `5`, and `7`.

| Retrieval depth | Source-match | Facts matched | Mean latency | Observed answer behavior |
|---|---:|---:|---:|---|
| `k=3` | 5/5 | 11/20 | 2943 ms | Identified the right story on every question, but missed key multi-section details: omitted John Clay's real identity in Q1 (`1/5`), omitted the counterfeiting operation in Q4 (`2/3`), and omitted the smoke-rocket fire ruse in Q5 (`1/3`). |
| `k=5` | 5/5 | 14/20 | 3005 ms | Improved fact recall (+3 facts) with almost no latency penalty (+62 ms). Recovered the counterfeiting half-crown operation in Q4 (`3/3`) and the smoke-rocket/fire ruse in Q5 (`2/3`), though Q1 still omitted John Clay's name (`1/5`). |
| `k=7` | 5/5 | 14/20 | 3218 ms | Matched `14/20` facts (+275 ms over `k=3`). Recovered John Clay's real identity in Q1 (`2/5`), Ryder stuffing the gem down the goose's throat in Q3 (`3/3`), and Stark's press kill-mechanism in Q4 (`2/3`), though Q4 omitted the word "counterfeit" in favor of describing the press trap. |

**Interpretation:** Moving from `k=3` to `k=5` delivered the best balance of completeness and speed—lifting automated fact matches from **11/20 (55%)** to **14/20 (70%)** while adding only **62 ms** of mean latency. Increasing further to `k=7` recovered deeper multi-hop details (such as John Clay's identity in Q1 and Ryder's confession in Q3), but also introduced mild context trade-offs where the model emphasized the press kill-mechanism over the counterfeiting motive in Q4, keeping the automated substring score at `14/20` while adding latency.

## Optional Extension: Did Hybrid Retrieval and Reranking Help?

I compared dense Qdrant retrieval with a hybrid candidate set from dense retrieval and BM25, followed by cross-encoder reranking. I used the same two predefined and three learner-authored questions, with seven final chunks per question.

| Retrieval metric | Dense | Hybrid + rerank |
|---|---:|---:|
| Expected story present in top 7 | 5/5 | 5/5 |
| Mean retrieval latency | 482 ms | 812 ms |

Hybrid + rerank was about **68.5% slower** (330 ms additional mean retrieval time) without improving story-level source matches. The clearest section-level difference appeared in the Blue Carbuncle question: dense retrieval included **James Ryder Confesses** among its top seven passages, while hybrid + rerank did not. That section is important for explaining how the gemstone entered the goose. Both methods retrieved relevant sections for the other questions, but neither method's result list by itself proved that the final answer would include every necessary event.

For this small narrative corpus, I found no measured story-level accuracy benefit from hybrid + rerank, and the additional latency was a disadvantage. I would keep dense retrieval as the baseline. This was a **retrieval-only comparison**: I did not run a controlled generated-answer comparison for the two methods, so I cannot conclude that dense retrieval always produces better answers. The result reinforced that a more complex retrieval architecture should earn its cost through demonstrated improvements in relevant evidence and grounded answers.