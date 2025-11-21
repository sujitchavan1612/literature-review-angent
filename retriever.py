from embeddings import get_embedding
from vectorstore import cosine_similarity

def rank_documents(query, docs):
    query_emb = get_embedding(query)

    ranked = []
    for doc in docs:
        emb = get_embedding(doc["text"][:1000])  # small piece
        score = cosine_similarity(query_emb, emb)
        ranked.append((score, doc))

    ranked.sort(reverse=True, key=lambda x: x[0])
    return [d for _, d in ranked]
