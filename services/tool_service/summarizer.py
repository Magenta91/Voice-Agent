import os
import logging
from groq import Groq
from file_ops import validate_path
from typing import Optional

logger = logging.getLogger(__name__)

async def summarize_text(content: str, filename: Optional[str] = None) -> dict:
    """
    Summarize text using Groq LLaMA
    Optionally save to file
    
    Args:
        content: Text to summarize
        filename: Optional target filename
    
    Returns:
        dict with intent, result, file_path, and status
    """
    logger.info(f"Summarizing text: {len(content)} characters")
    
    try:
        # Generate summary
        prompt = f"""Summarize the following text concisely:

{content}

Provide a clear, brief summary."""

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
                {"role": "system", "content": "You are a helpful assistant that creates clear, concise summaries."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=500
        )
        
        summary = response.choices[0].message.content.strip()
        
        # Save to file if filename provided
        file_path = None
        if filename:
            validated_path = validate_path(filename)
            
            with open(validated_path, "w") as f:
                f.write(summary)
            
            file_path = f"output/{os.path.basename(validated_path)}"
            logger.info(f"Summary saved to: {file_path}")
        
        return {
            "intent": "summarize_text",
            "result": summary,
            "file_path": file_path,
            "status": "success"
        }
    
    except ValueError as e:
        logger.error(f"Path validation error: {str(e)}")
        raise
    
    except Exception as e:
        logger.error(f"Summarization error: {str(e)}")
        raise
