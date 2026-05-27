# RAG-Based Customer Support Assistant 🤖📚

An intelligent Customer Support Assistant built with **Retrieval-Augmented Generation (RAG)**, **LangGraph**, and a native **Human-In-The-Loop (HITL)** fallback mechanic. This project efficiently handles domain-specific inquiries by scanning locally embedded PDF knowledge bases before defaulting to a human agent when queries fall outside algorithmic confidence.

## Features ✨
- **Zero-Cost Indexing**: Utilizes HuggingFace's `SentenceTransformers` to generate embeddings locally, avoiding high external vectorization API costs.
- **Fail-Fast Grader Node**: An LLM-based logical gateway that validates retrieved ChromaDB chunks against the user query. This prevents the generator from burning API tokens on hallucinated answers to out-of-scope questions.
- **Stateful Workflow (LangGraph)**: Models the intelligence flow as a deterministic state machine, allowing execution to seamlessly traverse nodes or halt cleanly.
- **HITL Escalation**: Dynamic workflow interruption that pauses the system upon low confidence, queries the human agent via terminal `stdin`, and injects their response directly into the conversation state.

## Architecture 🏗️
1. **Document Ingestion**: `PyPDFLoader` -> `RecursiveCharacterTextSplitter` -> `HuggingFace Embeddings` -> Local `Chroma` Database.
2. **LangGraph Pipeline**: 
    - `Retrieve`: Queries Chroma for top-k contextual semantic matches.
    - `Grade`: Evaluates the relevance of the retrieved vectors (Outputs purely 'yes' or 'no').
    - `Conditional Router`: Routes the state to Generation (if 'yes') or HITL (if 'no' or if an exception is thrown).
    - `Generate / Escalate`: The final LLM response utilizing Groq's high-speed inference, OR the human's manual input.

## System Design and Documentation 📄
For deep technical explorations into the design choices, prompt structure, API IO payloads, and challenges:
- **[High-Level Design (HLD)](docs/HLD.pdf)**
- **[Low-Level Design (LLD)](docs/LLD.pd9f)**
- **[Technical Documentation](docs/Technical_Documentation.pdf)**

## Getting Started 🚀

### Prerequisites
- Python 3.9+
- A [Groq API Key](https://console.groq.com/keys) for high-speed Llama-3.1 inference.

### Installation
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up the environment file. Rename `.env.example` to `.env` and insert your API key:
   ```env
   GROQ_API_KEY=gsk_your_api_key_here
   ```

### Running the Project
1. **Ingest the Knowledge Base**: Place your target PDF inside the `data/` folder (e.g., `US-Customer-Support-Handbook.pdf`) and run the vector initialization logic:
   ```bash
   python src/vector_store.py
   ```
2. **Start the Interactive Agent**:
   - **Terminal UI**: 
     ```bash
     python src/hitl_handler.py
     ```
   - **Streamlit Web UI** (Recommended):
     ```bash
     streamlit run app.py
     ```
3. **Test the System**: 
   - Ask a relevant question based on the PDF to see the Generator at work!
   - Ask an irrelevant question (e.g. "What is the capital of France?") to trigger the HITL pause and inject your own answer.
