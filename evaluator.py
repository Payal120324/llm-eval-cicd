from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

def similarity_score(expected, generated):

    expected_embedding = model.encode([expected])
    generated_embedding = model.encode([generated])

    score = cosine_similarity(
        expected_embedding,
        generated_embedding
    )[0][0]

    return float(score)