from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector = embeddings.embed_query("Local AI is fast and private.")
print('Query embedding:')
print(vector)

documents = ["Local AI is fast and private.", "Local AI is secure."]
vectors = embeddings.embed_documents(documents)
print('Document embeddings:')
print(vectors)