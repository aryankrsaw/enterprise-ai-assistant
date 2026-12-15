from app.rag.vector_store import collection
from app.rag.embeddings import create_embeddings

SIMILARITY_THRESHOLD = 1.65


def search_similar_chunks(query: str, top_k: int = 3):

    # 1. Check whether documents exist
    total_documents = collection.count()

    if total_documents == 0:
        return []

    # 2. Generate query embedding
    query_embedding = create_embeddings([query])

    if query_embedding is None:
        raise ValueError("Failed to generate query embedding")

    # 3. Limit results to available documents
    n_results = min(top_k, total_documents)

    # 4. Search ChromaDB
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=n_results,
        include=["documents", "distances"]
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    # 5. Filter results using similarity threshold
    retrieved_results = []

    for document, distance in zip(documents, distances):

        if distance <= SIMILARITY_THRESHOLD:

            retrieved_results.append({
                "text": document,
                "distance": distance
            })

    return retrieved_results