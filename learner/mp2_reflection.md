# MP2 Reflection

## What worked

I built a RAG pipeline directly with Python, OpenAI (`text-embedding-3-small` and `gpt-4o-mini`), and Qdrant, without LangChain or LlamaIndex. It loaded all five Sherlock Holmes story summaries, created 91 chunks, and successfully ingested them into the `mp2_sherlock` collection. Keeping the story filename, title, and section with each chunk made the generated citations traceable.

In the initial validation, all five questions cited their expected story (5/5 source matches). This showed that dense retrieval reliably identified the relevant story for this small corpus, although it did not establish that every answer was complete or fully supported.

## What didn't work

The initial automated validator matched only 5 of 22 expected facts, despite 5/5 correct story matches. Some low scores appeared to reflect differences in wording rather than incorrect meaning, but manual review also revealed genuine gaps. The first answer about Victor Hatherley omitted the attempted murder, and a later answer still left out his escape and loss of his thumb. One answer about Irene Adler stated that she went to America, an unsupported destination relative to the supplied summary's account of her departure for the Continent.

This showed that correct source citations do not automatically guarantee claim-level factual grounding. It also showed that multi-part narrative questions can require passages from several sections.

## What I'd change

With another five hours, I would add claim-level verification: check each generated factual statement against retrieved excerpts and remove or qualify unsupported details. I would also improve multi-part question handling by explicitly checking whether the answer covers the cause, sequence of events, and outcome where relevant.

I tested increasing the number of retrieved chunks from `k=5` to `k=7`. The later answers included more narrative details, such as Ryder's concealment of the gemstone and Stark's attempted murder, but some details remained missing. I would evaluate several retrieval depths using the same five questions, recording answer completeness, groundedness, and end-to-end latency before selecting a default.

## One surprise

I was surprised that 100% story-level source matching coexisted with only 5/22 automated fact matches and at least one unsupported detail in a generated answer. The experiment taught me to distinguish story retrieval, section relevance, answer completeness, and factual faithfulness rather than treating a correct citation as proof of a correct answer.

## Retrieval Depth Experiment: k=3, k=5, and k=7

I examined how the number of retrieved chunks affected answers to the Sherlock Holmes questions. The table distinguishes the initial validation from later qualitative answer reviews; I did not run an identical five-question, scored evaluation at every `k` value.

| Retrieval depth | Evidence recorded | Observation | Limitation |
|---|---|---|---|
| `k=3` | The original pipeline configuration used a top-3 retrieval default. The initial validation reported **5/5 expected-story matches** and **5/22 automated expected-fact matches**. | Correct story selection was possible even with a small context window, but answers were not consistently complete. | The saved validation output did not record the effective `k`, so these scores should **not** be treated as a confirmed controlled `k=3` result without checking the script used for that run. |
| `k=5` | I manually reviewed generated answers for learner questions Q3-Q5 using `answer(question, k=5)`. | Q3 identified Ryder but omitted the concealment and goose mix-up; Q4 explained counterfeiting but omitted the attack and escape; Q5 explained the staged fire and missing photograph but lacked some details of Adler's recognition. | Qualitative review only; no separate fact-match or latency summary was recorded for this setting. |
| `k=7` | I reran the same three learner questions with `answer(question, k=7)`. | Q3 included Ryder hiding the gem in a goose; Q4 included Stark's attempted murder; Q5 described the sliding panel and Adler leaving with the photograph. | Some details were still missing or unsupported; no comparable five-question automated score was recorded. |

**Interpretation:** Moving from five to seven retrieved chunks improved the completeness of these three observed answers, but did not guarantee factual faithfulness. I cannot claim a measured score improvement across `k=3`, `k=5`, and `k=7` without running the same questions and evaluator under each setting. My next experiment would fix the prompt and model, run all five questions at each `k`, and compare grounded fact coverage, unsupported claims, and end-to-end latency.


## Optional Extension: Did Hybrid Retrieval and Reranking Help?

I compared dense Qdrant retrieval with a hybrid candidate set from dense retrieval and BM25, followed by cross-encoder reranking. I used the same two predefined and three learner-authored questions, with seven final chunks per question.

| Retrieval metric | Dense | Hybrid + rerank |
|---|---:|---:|
| Expected story present in top 7 | 5/5 | 5/5 |
| Mean retrieval latency | 482 ms | 812 ms |

Hybrid + rerank was about **68.5% slower** (330 ms additional mean retrieval time) without improving story-level source matches. The clearest section-level difference appeared in the Blue Carbuncle question: dense retrieval included **James Ryder Confesses** among its top seven passages, while hybrid + rerank did not. That section is important for explaining how the gemstone entered the goose. Both methods retrieved relevant sections for the other questions, but neither method's result list by itself proved that the final answer would include every necessary event.

For this small narrative corpus, I found no measured story-level accuracy benefit from hybrid + rerank, and the additional latency was a disadvantage. I would keep dense retrieval as the baseline. This was a **retrieval-only comparison**: I did not run a controlled generated-answer comparison for the two methods, so I cannot conclude that dense retrieval always produces better answers. The result reinforced that a more complex retrieval architecture should earn its cost through demonstrated improvements in relevant evidence and grounded answers.
