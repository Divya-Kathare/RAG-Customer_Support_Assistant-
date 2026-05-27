import os
import sys
from typing import List, TypedDict
from langchain_core.documents import Document
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from vector_store import VectorStoreManager
from grader import get_grader
from generator import get_generator

# State Schema
class GraphState(TypedDict):
    """Represents the state of our graph."""
    question: str
    documents: List[Document]
    generation: str
    escalate: bool

def retrieve(state: GraphState):
    print("---NODE: RETRIEVE---")
    question = state["question"]
    # Re-initialize vector store connection
    db_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../chroma_db")
    manager = VectorStoreManager(persist_directory=db_dir)
    retriever = manager.get_retriever(k=3)
    documents = retriever.invoke(question)
    print(f"Retrieved {len(documents)} documents.")
    return {"documents": documents, "question": question}

def grade_documents(state: GraphState):
    print("---NODE: GRADE DOCUMENTS---")
    question = state["question"]
    documents = state["documents"]
    
    grader = get_grader()
    filtered_docs = []
    
    for doc in documents:
        try:
            grade = grader.invoke({"question": question, "document": doc.page_content})
            if "yes" in grade.lower():
                print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(doc)
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
                continue
        except Exception as e:
            print(f"---GRADE ERROR (Defaulting to Irrelevant): {e}---")
            continue
            
    # If no relevant docs, trigger escalation
    escalate = len(filtered_docs) == 0
    return {"documents": filtered_docs, "escalate": escalate}

def generate(state: GraphState):
    print("---NODE: GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    context = "\n\n".join(doc.page_content for doc in documents)
    generator = get_generator()
    generation = generator.invoke({"context": context, "question": question})
    return {"generation": generation}

def human_escalation(state: GraphState):
    print("---NODE: HUMAN ESCALATION (HITL)---")
    # This node acts as a breakpoint. LangGraph pauses BEFORE it executes.
    # We pass and update the state externally in the hitl_handler.
    pass

def route_question(state: GraphState):
    print("---EDGE: ROUTING---")
    if state["escalate"]:
        print("---ROUTE: TO HITL FOR ESCALATION---")
        return "human_escalation"
    else:
        print("---ROUTE: TO GENERATION---")
        return "generate"

# Build Graph
builder = StateGraph(GraphState)
builder.add_node("retrieve", retrieve)
builder.add_node("grade_documents", grade_documents)
builder.add_node("generate", generate)
builder.add_node("human_escalation", human_escalation)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade_documents")
builder.add_conditional_edges(
    "grade_documents",
    route_question,
    {
        "generate": "generate",
        "human_escalation": "human_escalation",
    }
)
builder.add_edge("generate", END)
builder.add_edge("human_escalation", END)

# In-memory checkpointer 
memory = MemorySaver()
graph = builder.compile(checkpointer=memory, interrupt_before=["human_escalation"])
