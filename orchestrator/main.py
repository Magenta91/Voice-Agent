import logging
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from typing import Optional
from graph import build_graph
from state import ConversationState
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

# Validate API key at startup
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY environment variable is not set")

app = FastAPI(title="Orchestrator Agent", version="1.0.0")

# Build LangGraph
graph = build_graph()

@app.post("/chat")
async def chat(
    audio_file: UploadFile = File(...),
    session_id: str = Form(...),
    confirmed: Optional[str] = Form(None)
):
    """
    Main chat endpoint - orchestrates full pipeline
    """
    logger.info(f"Chat request: session_id={session_id}, confirmed={confirmed}")
    
    try:
        # Read audio file
        audio_bytes = await audio_file.read()
        
        # Initialize state
        initial_state: ConversationState = {
            "session_id": session_id,
            "audio_file_bytes": audio_bytes,
            "transcription": None,
            "intents": [],
            "awaiting_confirmation": False,
            "confirmed": confirmed == "true" if confirmed else False,
            "tool_results": [],
            "memory_saved": False,
            "response": "",
            "error": None
        }
        
        # Run graph
        logger.info("Invoking LangGraph pipeline")
        final_state = await graph.ainvoke(initial_state)
        
        # Build response
        response = {
            "session_id": final_state["session_id"],
            "transcription": final_state.get("transcription", ""),
            "intents": [i["label"] for i in final_state.get("intents", [])],
            "awaiting_confirmation": final_state.get("awaiting_confirmation", False),
            "tool_results": final_state.get("tool_results", []),
            "response": final_state.get("response", "")
        }
        
        logger.info(f"Pipeline complete: awaiting_confirmation={response['awaiting_confirmation']}")
        
        return response
    
    except Exception as e:
        logger.error(f"Pipeline error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "response": "I ran into an issue processing your request. Please try again."
            }
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        if not os.getenv("GROQ_API_KEY"):
            return {
                "status": "unhealthy",
                "service": "orchestrator",
                "reason": "GROQ_API_KEY not set"
            }
        
        return {"status": "ok", "service": "orchestrator"}
    
    except Exception as e:
        return {
            "status": "unhealthy",
            "service": "orchestrator",
            "reason": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005)
