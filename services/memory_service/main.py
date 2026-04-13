import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from store import MemoryStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Memory Service", version="1.0.0")

# Initialize memory store
memory_store = MemoryStore()

class ActionEntry(BaseModel):
    timestamp: str
    transcription: str
    intents: List[str]
    actions_taken: List[str]
    results: List[str]
    status: str

@app.post("/history/{session_id}")
async def append_history(session_id: str, entry: ActionEntry):
    """
    Append an action entry to session history
    """
    logger.info(f"Appending to history: session_id={session_id}, status={entry.status}")
    
    try:
        memory_store.append(session_id, entry.dict())
        count = memory_store.count(session_id)
        
        logger.info(f"Entry appended: session_id={session_id}, total_entries={count}")
        
        return {
            "session_id": session_id,
            "status": "success",
            "count": count
        }
    
    except Exception as e:
        logger.error(f"Error appending history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}")
async def get_history(session_id: str):
    """
    Retrieve full session history
    """
    logger.info(f"Retrieving history: session_id={session_id}")
    
    try:
        entries = memory_store.get(session_id)
        count = len(entries)
        
        logger.info(f"History retrieved: session_id={session_id}, count={count}")
        
        return {
            "session_id": session_id,
            "entries": entries,
            "count": count
        }
    
    except Exception as e:
        logger.error(f"Error retrieving history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """
    Clear session history
    """
    logger.info(f"Clearing history: session_id={session_id}")
    
    try:
        memory_store.clear(session_id)
        
        logger.info(f"History cleared: session_id={session_id}")
        
        return {
            "session_id": session_id,
            "status": "cleared"
        }
    
    except Exception as e:
        logger.error(f"Error clearing history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok", "service": "memory"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8004)
