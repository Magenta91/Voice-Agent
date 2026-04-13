import logging
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from transcriber import transcribe_audio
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

app = FastAPI(title="STT Service", version="1.0.0")

@app.post("/transcribe")
async def transcribe(audio_file: UploadFile = File(...)):
    """
    Transcribe audio file to text using Groq Whisper API
    """
    logger.info(f"Transcription request: filename={audio_file.filename}, content_type={audio_file.content_type}")
    
    # Read audio file
    audio_bytes = await audio_file.read()
    file_size_mb = len(audio_bytes) / (1024 * 1024)
    
    logger.info(f"Audio file size: {file_size_mb:.2f} MB")
    
    # Check file size limit (25 MB)
    if file_size_mb > 25:
        logger.warning(f"Audio file too large: {file_size_mb:.2f} MB")
        raise HTTPException(
            status_code=413,
            detail="Audio file exceeds 25 MB limit"
        )
    
    # Check minimum file size (rough heuristic for 0.5 seconds)
    if len(audio_bytes) < 1000:
        logger.warning("Audio file too small or empty")
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unintelligible_audio",
                "detail": "Audio could not be transcribed — please try again"
            }
        )
    
    # Transcribe
    try:
        result = await transcribe_audio(audio_bytes, audio_file.filename)
        logger.info(f"Transcription successful: length={len(result['transcription'])} chars")
        return result
    
    except ValueError as e:
        # Unintelligible audio
        logger.warning(f"Unintelligible audio: {str(e)}")
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unintelligible_audio",
                "detail": str(e)
            }
        )
    
    except Exception as e:
        logger.error(f"Transcription error: {str(e)}")
        raise HTTPException(
            status_code=503,
            detail={"error": "AI service temporarily unavailable — please retry in a moment"}
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check if API key is set
        if not os.getenv("GROQ_API_KEY"):
            return {
                "status": "unhealthy",
                "service": "stt",
                "reason": "GROQ_API_KEY not set"
            }
        
        return {"status": "ok", "service": "stt"}
    
    except Exception as e:
        return {
            "status": "unhealthy",
            "service": "stt",
            "reason": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
