from mp2_rag import answer, qdrant

questions = [
    "How did the valuable blue carbuncle end up inside a Christmas goose, and who was responsible for stealing it?",

    "Why was Victor Hatherley hired to inspect a hydraulic press, and what happened when he discovered its true purpose?",

    "How did Sherlock Holmes discover where Irene Adler kept the compromising photograph, and why was he ultimately unable to recover it for the King of Bohemia?"
]

try:
    for i, question in enumerate(questions, start=3):
        result = answer(question, k=7)

        print(f"\nQUESTION {i}")
        print(result["answer"])
        print(result["citations"])

finally:
    qdrant.close()