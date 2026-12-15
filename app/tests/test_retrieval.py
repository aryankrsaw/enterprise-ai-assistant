from app.rag.retrieval import search_similar_chunks


queries = [
    # Relevant queries
    "What are the standard working hours?",
    "When is the lunch break?",
    "How many annual leaves are provided?",
    "What is the sick leave entitlement?",
    "What are the rules for remote working?",

    # Unrelated queries
    "What is the capital of France?",
    "Who invented the telephone?",
    "Explain quantum computing.",
    "What is the distance between Earth and Mars?",
    "Who won the FIFA World Cup?"
]


for query in queries:

    print("\n" + "=" * 60)
    print("QUERY:", query)
    print("=" * 60)

    results = search_similar_chunks(
        query=query,
        top_k=3
    )

    if not results:
        print("No documents found.")
        continue

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Distance:", result["distance"])
        print("Content:", result["text"])