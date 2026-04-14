import os
import logging
import json
from groq import Groq

logger = logging.getLogger(__name__)

CLASSIFICATION_PROMPT = """You are an intent classifier for a voice-controlled AI agent.

Analyze the user's message and classify it into one or more of these intents:
- create_file: User wants to create a new file
- write_code: User wants to generate code and save it
- summarize_text: User wants to summarize text
- general_chat: General conversation or questions

For each detected intent, extract relevant parameters:
- filename: The target filename (if mentioned)
- content: The text content to process (for summarize_text)
- language: Programming language (for write_code)

IMPORTANT: Return ONLY a valid JSON array. No markdown, no explanation, no extra text.

Format:
[
  {"label": "intent_name", "parameters": {"filename": "...", "content": "...", "language": "..."}},
  ...
]

If a parameter is not applicable, set it to null.

Examples:

User: "Create a file called notes.txt"
[{"label": "create_file", "parameters": {"filename": "notes.txt", "content": null, "language": null}}]

User: "Write a Python retry function and save it to retry.py"
[{"label": "write_code", "parameters": {"filename": "retry.py", "content": "retry function", "language": "python"}}]

User: "Summarize this text and save it to summary.txt: Machine learning is a subset of AI"
[{"label": "summarize_text", "parameters": {"filename": "summary.txt", "content": "Machine learning is a subset of AI", "language": null}}, {"label": "create_file", "parameters": {"filename": "summary.txt", "content": null, "language": null}}]

User: "What is Docker?"
[{"label": "general_chat", "parameters": {"filename": null, "content": "What is Docker?", "language": null}}]

IMPORTANT: For general_chat intent, ALWAYS set the "content" parameter to the full user message text.

Now classify this message:
"""

async def classify_intent(text: str, session_id: str) -> dict:
    """
    Classify user intent using Groq LLaMA 3.3 70B
    
    Args:
        text: Transcribed user message
        session_id: Session identifier
    
    Returns:
        dict with intents list, session_id, and raw_text
    """
    logger.info(f"Classifying intent for: {text[:100]}...")
    
    try:
        # Workaround for Groq SDK bug with proxies parameter
        from groq import Groq
        import groq._base_client
        
        # Monkey patch to remove proxies from kwargs
        original_init = groq._base_client.SyncHttpxClientWrapper.__init__
        def patched_init(self, *args, **kwargs):
            kwargs.pop('proxies', None)
            return original_init(self, *args, **kwargs)
        groq._base_client.SyncHttpxClientWrapper.__init__ = patched_init
        
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": CLASSIFICATION_PROMPT},
                {"role": "user", "content": text}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        raw_response = response.choices[0].message.content.strip()
        logger.info(f"Raw classification response: {raw_response}")
        
        # Parse JSON response
        try:
            intents_data = json.loads(raw_response)
            
            # Validate structure
            if not isinstance(intents_data, list):
                logger.warning("Response is not a list, defaulting to general_chat")
                intents_data = [{"label": "general_chat", "parameters": {"filename": None, "content": text, "language": None}}]
            
            # If empty list, default to general_chat
            if len(intents_data) == 0:
                logger.warning("Empty intent list, defaulting to general_chat")
                intents_data = [{"label": "general_chat", "parameters": {"filename": None, "content": text, "language": None}}]
            
            # Post-process: ensure general_chat has content set to the user text
            for intent in intents_data:
                if intent["label"] == "general_chat" and not intent["parameters"].get("content"):
                    intent["parameters"]["content"] = text
            
            return {
                "intents": intents_data,
                "session_id": session_id,
                "raw_text": text
            }
        
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            # Graceful fallback
            return {
                "intents": [{"label": "general_chat", "parameters": {"filename": None, "content": text, "language": None}}],
                "session_id": session_id,
                "raw_text": text
            }
    
    except Exception as e:
        logger.error(f"Groq API error: {str(e)}")
        raise
