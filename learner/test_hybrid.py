from mp2_rag import (
    load_corpus,
    chunk_document,
    retrieve,
    CORPUS_DIR,
    qdrant
)

from mp2_rag import hybrid_rerank_retrieve


questions = [
    "How did James Ryder hide the blue carbuncle?",

    "What happened to Victor Hatherley after he discovered the counterfeiting operation?",

    "How did Irene Adler recognize Holmes and escape with the photograph?"
]


def main():

    docs = load_corpus(CORPUS_DIR)

    chunks = []

    for doc in docs:
        chunks.extend(chunk_document(doc))

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)

        print("\nDENSE RETRIEVAL")

        dense = retrieve(question, k=7)

        for item in dense:
            print(
                item["title"],
                "|",
                item["section"]
            )

        print("\nHYBRID + RERANK")

        hybrid = hybrid_rerank_retrieve(
            question,
            chunks,
            candidate_k=12,
            final_k=7
        )

        for item in hybrid:
            print(
                item["title"],
                "|",
                item["section"],
                "| Score:",
                round(item["rerank_score"], 3)
            )


try:
    main()
finally:
    qdrant.close()