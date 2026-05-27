import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

def mock_route_test():
    """Mock testing the routing logic independently"""
    from graph_workflow import route_question
    
    print("Testing Normal Query Route...")
    state = {"escalate": False, "question": "", "documents": [], "generation": ""}
    assert route_question(state) == "generate", "Should route to generate"
    
    print("Testing HITL Escalation Route...")
    state = {"escalate": True, "question": "", "documents": [], "generation": ""}
    assert route_question(state) == "human_escalation", "Should route to HITL"
    print("All routing logic assertions passed.")

if __name__ == "__main__":
    print("Running unit tests on the LangGraph router workflow...")
    mock_route_test()
