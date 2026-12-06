import dotenv
import os
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

# def find_closest(query, sentences):
#     model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
#     sentence_embeddings = model.encode(sentences)
#     query_embeddings = model.encode([query])
#     closest_idx = 0
#     closest_score = -1
#     for idx, vector in enumerate(sentence_embeddings):
#         similarity = util.cos_sim(query_embeddings, vector)
#         if similarity > closest_score:
#             closest_score = similarity
#             closest_idx = idx
#     return sentences[closest_idx]


def main():
    sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
]
    # query = "i am happy"
    # closest_Sentence = find_closest(query, sentences)
    # print(f"Closest sentence to '{query}' is '{closest_Sentence}'")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    query = "That is a happy person"
    sentence_embeddings = model.encode(sentences)
    query_embeddings = model.encode([query])
    results = util.semantic_search(query_embeddings, sentence_embeddings, top_k=1)
    print(results)

if __name__ == "__main__":
    main()