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

    return message.content[0].text  # ✅ return added


def summarize_document(collection):
    """Summarize the entire uploaded document."""

    # Step 1: Retrieve many chunks from the whole document
    results = collection.query(
        query_texts=["main topics key points summary introduction conclusion"],
        n_results=15
    )

    # Step 2: Join all chunks into one big block of text
    context = "\n\n".join(results["documents"][0])

    # Step 3: Build a clear summarization prompt
    prompt = f"""You are an expert document summarizer.

Using the document content below, provide a thorough summary with:
1. Overview — what is this document about (2-3 sentences)
2. Key Points — the most important ideas (bullet points)
3. Conclusions — final takeaways or recommendations

DOCUMENT CONTENT:
{context}

Provide a well structured and easy to read summary."""

    # Step 4: Send to Claude
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}]
    )

    return message.content[0].text  # ✅ only once