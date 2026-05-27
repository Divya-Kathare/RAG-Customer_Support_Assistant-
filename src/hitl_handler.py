import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from graph_workflow import graph

def run_query(query: str, thread_id: str = "thread-1"):
    print(f"\n[USER]: {query}")
    print("=" * 60)
    config = {"configurable": {"thread_id": thread_id}}
    
    # Stream the graph execution
    events = graph.stream(
        {"question": query, "documents": [], "generation": "", "escalate": False},
        config,
        stream_mode="values"
    )
    for event in events:
        pass  # Just flush the output
        
    # Check if we hit the breakpoint
    state = graph.get_state(config)
    
    if state.next and state.next[0] == 'human_escalation':
        print("\n" + "!" * 40)
        print("!!! SYSTEM ESCALATION TRIGGERED !!!")
        print("!" * 40)
        print("I am unable to find relevant context in the database to answer this question.")
        print("Pausing execution for Human-In-The-Loop Agent...")
        
        # HITL Agent interacts
        human_answer = input("\n[HUMAN AGENT] Provide manual response (or type 'cancel' to abort): ")
        
        if human_answer.lower() != 'cancel':
            # Update state with human answer
            graph.update_state(config, {"generation": f"[Human Assessed]: {human_answer}"}, as_node="human_escalation")
            # Resume graph execution where it left off
            for event in graph.stream(None, config, stream_mode="values"):
                pass
                
    # Final Output
    final_state = graph.get_state(config)
    print("\n" + "=" * 60)
    print(f"[FINAL RESPONSE]:\n{final_state.values.get('generation')}")

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    if "GROQ_API_KEY" not in os.environ:
        print("Please configure GROQ_API_KEY in .env before running.")
        sys.exit(1)
        
    print("\n*** LangGraph Customer Support RAG Demo ***")
    print("Type 'exit' or 'quit' to close the assistant.")
    
    # Sample flow interacting through the terminal
    while True:
        try:
            q = input("\nEnter query: ")
            if q.lower() in ('exit', 'quit'):
                break
            run_query(q)
        except Exception as e:
            print(f"Error occurred: {e}")
            break
