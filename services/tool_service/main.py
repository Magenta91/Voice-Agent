import logging
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from file_ops import create_file
from code_gen import generate_code
from summarizer import summarize_text
from groq import Groq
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

app = FastAPI(title="Tool Service", version="1.0.0")

class ExecuteRequest(BaseModel):
    intent: str
    parameters: Dict[str, Any]
    session_id: str

@app.post("/execute")
async def execute(request: ExecuteRequest):
    """
    Execute tool action based on intent
    """
    logger.info(f"Execute request: intent={request.intent}, session_id={request.session_id}")
    
    try:
        intent = request.intent
        params = request.parameters
        
        if intent == "create_file":
            result = await create_file(
                filename=params.get("filename"),
                content=params.get("content")
            )
        
        elif intent == "write_code":
            result = await generate_code(
                filename=params.get("filename"),
                description=params.get("content"),
                language=params.get("language")
            )
        
        elif intent == "summarize_text":
            result = await summarize_text(
                content=params.get("content"),
                filename=params.get("filename")
            )
        
        elif intent == "general_chat":
            # Handle general chat inline
            user_message = params.get("content")
            
            if not user_message:
                logger.error("general_chat intent missing content parameter")
                raise HTTPException(
                    status_code=400,
                    detail={"error": "general_chat requires content parameter", "status": "error"}
                )
            
            # Workaround for Groq SDK bug
            from groq import Groq
            import groq._base_client
            original_init = groq._base_client.SyncHttpxClientWrapper.__init__
            def patched_init(self, *args, **kwargs):
                kwargs.pop('proxies', None)
                return original_init(self, *args, **kwargs)
            groq._base_client.SyncHttpxClientWrapper.__init__ = patched_init
            
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant. Provide clear, concise answers."},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            result = {
                "intent": "general_chat",
                "result": response.choices[0].message.content,
                "file_path": None,
                "status": "success"
            }
        
        else:
            logger.warning(f"Unknown intent: {intent}")
            raise HTTPException(
                status_code=400,
                detail={"error": f"Unknown intent: {intent}", "status": "error"}
            )
        
        logger.info(f"Execution successful: intent={intent}, status={result['status']}")
        return result
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.error(f"Execution error: {str(e)}")
        return {
            "intent": request.intent,
            "result": str(e),
            "file_path": None,
            "status": "error"
        }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        if not os.getenv("GROQ_API_KEY"):
            return {
                "status": "unhealthy",
                "service": "tool",
                "reason": "GROQ_API_KEY not set"
            }
        
        # Check if output directory exists
        if not os.path.exists("/app/output"):
            return {
                "status": "unhealthy",
                "service": "tool",
                "reason": "output directory not found"
            }
        
        return {"status": "ok", "service": "tool"}
    
    except Exception as e:
        return {
            "status": "unhealthy",
            "service": "tool",
            "reason": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
