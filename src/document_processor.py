import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split_pdf(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Loads a PDF document and splits it into chunks.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    print(f"Loading PDF from {file_path}...")
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    print(f"Splitting text... (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    
    return chunks

if __name__ == "__main__":
    # Test script for Phase 2
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(BASE_DIR, "data", "US-Customer-Support-Handbook.pdf")
    
    print(f"Resolved PDF Path: {pdf_path}")
    
    if os.path.exists(pdf_path):
        chunks = load_and_split_pdf(pdf_path)
        if chunks:
            print(f"Sample chunk: {chunks[0].page_content[:150]}...")
    else:
        print(f"Error: PDF not found at {pdf_path}")
