import logging
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from classifier import classify_intent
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

app = FastAPI(title="Intent Service", version="1.0.0")

class ClassifyRequest(BaseModel):
    text: str
    session_id: str

@app.post("/classify")
async def classify(request: ClassifyRequest):
    """
    Classify user intent from transcribed text
    Supports compound commands (multiple intents)
    """
    logger.info(f"Classification request: session_id={request.session_id}, text_length={len(request.text)}")
    
    try:
        result = await classify_intent(request.text, request.session_id)
        logger.info(f"Classification result: intents={result['intents']}")
        return result
    
    except Exception as e:
        logger.error(f"Classification error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={"error": str(e)}
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        if not os.getenv("GROQ_API_KEY"):
            return {
                "status": "unhealthy",
                "service": "intent",
                "reason": "GROQ_API_KEY not set"
            }
        
        return {"status": "ok", "service": "intent"}
    
    except Exception as e:
        return {
            "status": "unhealthy",
            "service": "intent",
            "reason": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
