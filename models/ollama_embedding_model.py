from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5", dimensions=32)
vector = embeddings.embed_query("Local AI is fast and private.")
print('Query embedding:')
print(vector)

documents = ["Local AI is fast and private.", "Local AI is secure."]
vectors = embeddings.embed_documents(documents)
print('Document embeddings:')
print(vectors)