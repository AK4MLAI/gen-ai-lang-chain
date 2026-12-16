from langchain_ollama import OllamaEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5", dimensions=300)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'Tell me about Sachin Tendulkar'

query_embedding = embeddings.embed_query(query)
document_embeddings = embeddings.embed_documents(documents)

similarities = cosine_similarity([query_embedding], document_embeddings)
print('Similarities:')
print(similarities)
most_similar_index = np.argmax(similarities)
print('Query:', query)
print('Most similar document:')
print(documents[most_similar_index])
print('Similarity score:')
print(similarities[0][most_similar_index])




