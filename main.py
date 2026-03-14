from src.document_loader import load_documents, split_documents
from src.vector_store import get_vector_store, add_documents
from src.rag_pipeline import ask_question, summarize_document  # 👈 imported summarize_document

def main():
    print("🚀 Starting RAG Pipeline...\n")

    # ✅ Step 5 — Connect to vector store first
    collection = get_vector_store()

    # ✅ Step 5 — Only load and index documents if collection is empty
    if collection.count() == 0:
        print("📄 No existing index found. Loading documents...")
        
        documents = load_documents("./data")
        if not documents:
            print("⚠️  No documents found in ./data folder!")
            print("    Add some .pdf or .txt files there and try again.")
            return
        
        chunks = split_documents(documents)
        add_documents(collection, chunks)
        print("✅ Documents indexed successfully!\n")
    
    else:
        # Documents already indexed — skip loading
        print(f"✅ Using existing index ({collection.count()} chunks found)\n")

    # Start the Q&A loop
    print("💬 RAG system ready!")
    print("    Type 'summarize' to summarize your document")
    print("    Type any question to ask about your document")
    print("    Type 'quit' to exit\n")

    while True:
        user_input = input("You: ").strip()

        # Exit
        if user_input.lower() == "quit":
            print("👋 Goodbye!")
            break

        # ✅ Step 4 — Summarize the document
        elif user_input.lower() == "summarize":
            print("\nClaude: Generating summary, please wait...\n")
            summary = summarize_document(collection)
            print(f"Claude: {summary}\n")

        # Ask a question
        elif user_input:
            answer = ask_question(collection, user_input)
            print(f"\nClaude: {answer}\n")
        
        # Empty input — just ask again
        else:
            print("Please type a question or 'summarize'\n")

if __name__ == "__main__":
    main()