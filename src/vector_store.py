import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

class VectorStoreManager:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        print("Initializing HuggingFace Embeddings (SentenceTransformers)...")
        # Ensure to install langchain-huggingface for the embeddings to work locally
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = None

    def create_vector_store(self, chunks):
        """Creates a new Chroma database from document chunks."""
        print(f"Creating vector store at {self.persist_directory}...")
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,  # Note: from_documents still uses embedding= per Langchain API, but Chroma() uses embedding_function=
            persist_directory=self.persist_directory
        )
        print("Vector store created successfully.")
        return self.vectorstore

    def load_vector_store(self):
        """Loads an existing Chroma database."""
        if not os.path.exists(self.persist_directory):
            raise FileNotFoundError(f"Vector store not found at {self.persist_directory}")
            
        print(f"Loading existing vector store from {self.persist_directory}...")
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        return self.vectorstore

    def get_retriever(self, k: int = 3):
        """Returns the retriever interface."""
        if not self.vectorstore:
            self.load_vector_store()
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

if __name__ == "__main__":
    import sys
    # Add src to path to import document_processor locally
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from document_processor import load_and_split_pdf
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(BASE_DIR, "data", "US-Customer-Support-Handbook.pdf")
    db_dir = os.path.join(BASE_DIR, "chroma_db")
    
    manager = VectorStoreManager(persist_directory=db_dir)
    print(f"Resolved PDF Path: {pdf_path}")
    print(f"Resolved DB Dir: {db_dir}")
    
    if not os.path.exists(db_dir):
        print(f"No existing DB found. Attempting to ingest PDF at {pdf_path}")
        if os.path.exists(pdf_path):
            chunks = load_and_split_pdf(pdf_path)
            manager.create_vector_store(chunks)
        else:
            print("PDF not found for initial setup.")
            sys.exit(1)
    else:
        manager.load_vector_store()
        
    retriever = manager.get_retriever()
    query = "What is the return policy?"
    print(f"\nTesting retrieval for query: '{query}'")
    results = retriever.invoke(query)
    for i, doc in enumerate(results):
        print(f"\nResult {i+1}:\n{doc.page_content}\n---")
