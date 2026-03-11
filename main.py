from src.document_loader import load_documents, split_documents
from src.vector_store import get_vector_store, add_documents
from src.rag_pipeline import ask_question

def main():
    print("🚀 Starting RAG Pipeline...\n")
    
    # 1. Load and split documents
    documents = load_documents("./data")
    if not documents:
        print("⚠️  No documents found in ./data folder!")
        print("    Add some .pdf or .txt files there and try again.")
        return
    
    chunks = split_documents(documents)
    
    # 2. Store in vector database
    collection = get_vector_store()
    add_documents(collection, chunks)
    
    # 3. Start Q&A loop
    print("\n💬 RAG system ready! Ask questions about your documents.")
    print("    Type 'quit' to exit.\n")
    
    while True:
        question = input("You: ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue
            
        answer = ask_question(collection, question)
        print(f"\nClaude: {answer}\n")

if __name__ == "__main__":
    main()