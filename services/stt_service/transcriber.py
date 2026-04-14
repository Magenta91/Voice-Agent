import os
import logging
import uuid
from groq import Groq
import tempfile

logger = logging.getLogger(__name__)

async def transcribe_audio(audio_bytes: bytes, filename: str) -> dict:
    """
    Transcribe audio using Groq Whisper API
    
    Args:
        audio_bytes: Raw audio file bytes
        filename: Original filename
    
    Returns:
        dict with transcription, session_id, and duration_seconds
    
    Raises:
        ValueError: If audio is unintelligible
        Exception: If API call fails
    """
    session_id = str(uuid.uuid4())
    
    # Write to temporary file (Groq SDK requires file path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp_file:
        tmp_file.write(audio_bytes)
        tmp_path = tmp_file.name
    
    try:
        logger.info(f"Calling Groq Whisper API: model=whisper-large-v3")
        
        # Workaround for Groq SDK bug with proxies parameter
        # Import and patch before creating client
        from groq import Groq
        import groq._base_client
        
        # Monkey patch to remove proxies from kwargs
        original_init = groq._base_client.SyncHttpxClientWrapper.__init__
        def patched_init(self, *args, **kwargs):
            kwargs.pop('proxies', None)  # Remove proxies if present
            return original_init(self, *args, **kwargs)
        groq._base_client.SyncHttpxClientWrapper.__init__ = patched_init
        
        # Now create client normally
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(filename, audio_file.read()),
                model="whisper-large-v3",
                response_format="json"
            )
        
        text = transcription.text.strip()
        
        # Check if transcription is empty or whitespace
        if not text:
            logger.warning("Transcription returned empty text")
            raise ValueError("Audio could not be transcribed — please try again")
        
        # Estimate duration (rough heuristic: 1 KB ≈ 0.1 seconds for compressed audio)
        duration_seconds = len(audio_bytes) / 10000
        
        logger.info(f"Transcription complete: {len(text)} characters")
        
        return {
            "transcription": text,
            "session_id": session_id,
            "duration_seconds": round(duration_seconds, 2)
        }
    
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
