import streamlit as st
import uuid
import os
import sys

# Ensure src is in the python path to allow importing from src
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.graph_workflow import graph

def init_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "awaiting_human" not in st.session_state:
        st.session_state.awaiting_human = False
    if "current_config" not in st.session_state:
        st.session_state.current_config = {"configurable": {"thread_id": st.session_state.thread_id}}

def main():
    st.set_page_config(page_title="RAG Support Assistant", page_icon="🤖")
    st.title("🤖 Customer Support Assistant")
    st.caption("RAG + LangGraph + HITL System")
    
    init_session()

    # Display chat messages
    for msg in st.session_state.messages:
        role = msg["role"]
        # Determine avatar/label based on role
        if role == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        elif role == "human_agent":
            with st.chat_message("assistant", avatar="🧑‍💼"):
                st.markdown(f"**[Escalated to Human]**\n\n{msg['content']}")
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg["content"])

    # Input handling
    if st.session_state.awaiting_human:
        st.warning("⚠️ Escalated to Human. System is waiting for a manual response.")
        human_response = st.chat_input("Enter manual response here...")
        
        if human_response:
            # Add to UI
            st.session_state.messages.append({"role": "human_agent", "content": human_response})
            
            # Update graph state with human response
            config = st.session_state.current_config
            graph.update_state(
                config, 
                {"generation": f"{human_response}"}, 
                as_node="human_escalation"
            )
            
            # Resume graph execution
            for _ in graph.stream(None, config, stream_mode="values"):
                pass
                
            # Finish up
            st.session_state.awaiting_human = False
            st.rerun()
            
    else:
        query = st.chat_input("Ask a question...")
        
        if query:
            # Add user query to state and display it
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
                
            config = st.session_state.current_config
            
            # Run graph
            with st.spinner("Processing query..."):
                events = graph.stream(
                    {"question": query, "documents": [], "generation": "", "escalate": False},
                    config,
                    stream_mode="values"
                )
                for _ in events:
                    pass
                    
                state = graph.get_state(config)
                
                # Check for escalation
                if state.next and state.next[0] == 'human_escalation':
                    st.session_state.awaiting_human = True
                    st.rerun()
                else:
                    # Generation complete
                    generation = state.values.get("generation", "No response generated.")
                    st.session_state.messages.append({"role": "assistant", "content": generation})
                    st.rerun()

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    if "GROQ_API_KEY" not in os.environ:
        st.error("Please configure GROQ_API_KEY in .env before running.")
        st.stop()
        
    main()
