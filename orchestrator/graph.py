import logging
from langgraph.graph import StateGraph, END
from state import ConversationState
from nodes import (
    transcribe,
    classify_intent,
    validate_hitl,
    execute_tools,
    save_memory,
    generate_response,
    handle_error
)

logger = logging.getLogger(__name__)

def should_execute_tools(state: ConversationState) -> str:
    """
    Conditional edge: determine if tools should execute or wait for confirmation
    """
    if state.get("awaiting_confirmation", False) and not state.get("confirmed", False):
        # Need confirmation, skip to response
        return "generate_response"
    else:
        # Execute tools
        return "execute_tools"

def should_handle_error(state: ConversationState) -> str:
    """
    Conditional edge: check if error occurred in transcription
    """
    if state.get("error"):
        return "handle_error"
    else:
        return "classify_intent"

def build_graph() -> StateGraph:
    """
    Build the LangGraph orchestration graph
    """
    logger.info("Building orchestration graph")
    
    # Create graph
    workflow = StateGraph(ConversationState)
    
    # Add nodes
    workflow.add_node("transcribe", transcribe)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("validate_hitl", validate_hitl)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("save_memory", save_memory)
    workflow.add_node("generate_response", generate_response)
    workflow.add_node("handle_error", handle_error)
    
    # Set entry point
    workflow.set_entry_point("transcribe")
    
    # Add edges
    workflow.add_conditional_edges(
        "transcribe",
        should_handle_error,
        {
            "classify_intent": "classify_intent",
            "handle_error": "handle_error"
        }
    )
    
    workflow.add_edge("classify_intent", "validate_hitl")
    
    workflow.add_conditional_edges(
        "validate_hitl",
        should_execute_tools,
        {
            "execute_tools": "execute_tools",
            "generate_response": "generate_response"
        }
    )
    
    workflow.add_edge("execute_tools", "save_memory")
    workflow.add_edge("save_memory", "generate_response")
    workflow.add_edge("generate_response", END)
    workflow.add_edge("handle_error", END)
    
    # Compile graph
    app = workflow.compile()
    
    logger.info("Graph built successfully")
    
    return app
