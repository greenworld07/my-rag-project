import chromadb
from chromadb.utils import embedding_functions

def get_vector_store(collection_name: str = "my_documents"):
    """Create or connect to a local ChromaDB vector store."""
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Use a free local embedding model
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()
    
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    return collection

def add_documents(collection, chunks):
    """Add document chunks to the vector store."""
    texts = [chunk.page_content for chunk in chunks]
    ids = [f"doc_{i}" for i in range(len(texts))]
    metadatas = [chunk.metadata for chunk in chunks]
    
    collection.add(documents=texts, ids=ids, metadatas=metadatas)
    print(f"💾 Stored {len(texts)} chunks in vector database")

def search_documents(collection, query: str, n_results: int = 10):
    """Search for the most relevant chunks for a query."""
    results = collection.query(query_texts=[query], n_results=n_results)
    return results["documents"][0]  # return list of relevant text chunks
