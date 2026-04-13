from typing import TypedDict, List, Optional, Dict, Any

class ConversationState(TypedDict):
    """
    State object for LangGraph orchestration
    """
    session_id: str
    audio_file_bytes: Optional[bytes]
    transcription: Optional[str]
    intents: List[Dict[str, Any]]  # List of {"label": str, "parameters": dict}
    awaiting_confirmation: bool
    confirmed: bool
    tool_results: List[Dict[str, Any]]
    memory_saved: bool
    response: str
    error: Optional[str]
