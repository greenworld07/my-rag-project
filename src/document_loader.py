from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_documents(data_folder: str):
    """Load all PDF and TXT files from a folder."""
    documents = []
    
    for filename in os.listdir(data_folder):
        filepath = os.path.join(data_folder, filename)
        
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())
            print(f"✅ Loaded PDF: {filename}")
            
        elif filename.endswith(".txt"):
            loader = TextLoader(filepath, encoding="utf-8")
            documents.extend(loader.load())
            print(f"✅ Loaded TXT: {filename}")
    
    return documents

def split_documents(documents):
    """Split documents into smaller chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,       # each chunk = ~500 characters
        chunk_overlap=250      # chunks overlap a little so context isn't lost
    )
    chunks = splitter.split_documents(documents)
    print(f"📦 Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks
