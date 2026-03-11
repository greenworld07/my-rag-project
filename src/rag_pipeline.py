import anthropic
import os
from dotenv import load_dotenv
from src.vector_store import search_documents

load_dotenv()

def ask_question(collection, question: str) -> str:
    """
    Main RAG function:
    1. Search your documents for relevant info
    2. Send that info + question to Claude
    3. Return Claude's answer
    """
    # Step 1: Find relevant document chunks
    relevant_chunks = search_documents(collection, question)
    context = "\n\n".join(relevant_chunks)
    
    # Step 2: Build the prompt
    prompt = f"""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have that information in the provided documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
    
    # Step 3: Send to Claude
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    
    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return message.content[0].text