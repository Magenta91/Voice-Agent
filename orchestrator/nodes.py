import logging
import httpx
from typing import Dict, Any
from state import ConversationState
import os
from groq import Groq
from datetime import datetime

logger = logging.getLogger(__name__)

# Service URLs
STT_SERVICE = "http://stt-service:8001"
INTENT_SERVICE = "http://intent-service:8002"
TOOL_SERVICE = "http://tool-service:8003"
MEMORY_SERVICE = "http://memory-service:8004"

async def transcribe(state: ConversationState) -> Dict[str, Any]:
    """
    Transcribe audio using STT service
    """
    logger.info(f"Node: transcribe - session_id={state['session_id']}")
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client_http:
            files = {"audio_file": ("audio.wav", state["audio_file_bytes"], "audio/wav")}
            response = await client_http.post(f"{STT_SERVICE}/transcribe", files=files)
            
            if response.status_code == 422:
                # Unintelligible audio
                error_data = response.json()
                logger.warning(f"Unintelligible audio: {error_data}")
                return {
                    "error": "unintelligible_audio",
                    "response": "I couldn't make out what you said. Please try recording again in a quieter environment."
                }
            
            response.raise_for_status()
            data = response.json()
            
            return {
                "transcription": data["transcription"]
            }
    
    except Exception as e:
        logger.error(f"Transcription error: {str(e)}")
        return {
            "error": str(e),
            "response": "I couldn't make out what you said. Please try recording again in a quieter environment."
        }

async def classify_intent(state: ConversationState) -> Dict[str, Any]:
    """
    Classify intent using Intent service
    """
    logger.info(f"Node: classify_intent - transcription={state['transcription'][:50]}...")
    
    try:
        async with httpx.AsyncClient(timeout=15.0) as client_http:
            payload = {
                "text": state["transcription"],
                "session_id": state["session_id"]
            }
            response = await client_http.post(f"{INTENT_SERVICE}/classify", json=payload)
            response.raise_for_status()
            data = response.json()
            
            return {
                "intents": data["intents"]
            }
    
    except Exception as e:
        logger.error(f"Intent classification error: {str(e)}")
        # Graceful fallback to general_chat
        return {
            "intents": [{"label": "general_chat", "parameters": {"filename": None, "content": state["transcription"], "language": None}}]
        }

async def validate_hitl(state: ConversationState) -> Dict[str, Any]:
    """
    Check if Human-in-the-Loop confirmation is needed
    """
    logger.info(f"Node: validate_hitl - intents={[i['label'] for i in state['intents']]}")
    
    # Check if any intent requires file write
    file_write_intents = ["create_file", "write_code"]
    needs_confirmation = any(intent["label"] in file_write_intents for intent in state["intents"])
    
    if needs_confirmation and not state.get("confirmed", False):
        # Build confirmation message
        intent_labels = [i["label"] for i in state["intents"]]
        filenames = [i["parameters"].get("filename") for i in state["intents"] if i["parameters"].get("filename")]
        
        if filenames:
            filename_str = ", ".join(filenames)
            response = f"I'm about to create or modify the following file(s): {filename_str}. Do you want to proceed?"
        else:
            response = f"I'm about to perform the following action(s): {', '.join(intent_labels)}. Do you want to proceed?"
        
        return {
            "awaiting_confirmation": True,
            "response": response
        }
    
    return {
        "awaiting_confirmation": False
    }

async def execute_tools(state: ConversationState) -> Dict[str, Any]:
    """
    Execute tools for all detected intents
    Supports compound commands
    """
    logger.info(f"Node: execute_tools - intents={[i['label'] for i in state['intents']]}")
    
    tool_results = []
    previous_result = None
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client_http:
            for intent_data in state["intents"]:
                intent_label = intent_data["label"]
                parameters = intent_data["parameters"]
                
                # Chain results: use previous output as content for next intent
                if previous_result and not parameters.get("content"):
                    parameters["content"] = previous_result
                
                payload = {
                    "intent": intent_label,
                    "parameters": parameters,
                    "session_id": state["session_id"]
                }
                
                try:
                    response = await client_http.post(f"{TOOL_SERVICE}/execute", json=payload)
                    response.raise_for_status()
                    result = response.json()
                    
                    tool_results.append(result)
                    
                    # Store result for chaining
                    if result.get("result"):
                        previous_result = result["result"]
                
                except Exception as e:
                    logger.error(f"Tool execution error for {intent_label}: {str(e)}")
                    tool_results.append({
                        "intent": intent_label,
                        "result": f"Error: {str(e)}",
                        "file_path": None,
                        "status": "error"
                    })
        
        return {
            "tool_results": tool_results
        }
    
    except Exception as e:
        logger.error(f"Execute tools error: {str(e)}")
        return {
            "tool_results": [{
                "intent": "unknown",
                "result": f"Error: {str(e)}",
                "file_path": None,
                "status": "error"
            }],
            "error": str(e)
        }

async def save_memory(state: ConversationState) -> Dict[str, Any]:
    """
    Save pipeline result to Memory service
    """
    logger.info(f"Node: save_memory - session_id={state['session_id']}")
    
    try:
        # Build action entry
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "transcription": state["transcription"],
            "intents": [i["label"] for i in state["intents"]],
            "actions_taken": [r["intent"] for r in state["tool_results"]],
            "results": [r["result"] for r in state["tool_results"]],
            "status": "success" if all(r["status"] == "success" for r in state["tool_results"]) else "partial"
        }
        
        async with httpx.AsyncClient(timeout=10.0) as client_http:
            response = await client_http.post(
                f"{MEMORY_SERVICE}/history/{state['session_id']}",
                json=entry
            )
            response.raise_for_status()
        
        return {
            "memory_saved": True
        }
    
    except Exception as e:
        logger.error(f"Memory save error: {str(e)}")
        return {
            "memory_saved": False,
            "error": str(e)
        }

async def generate_response(state: ConversationState) -> Dict[str, Any]:
    """
    Generate final natural language response using Groq LLaMA
    """
    logger.info(f"Node: generate_response - session_id={state['session_id']}")
    
    # If already has response (from HITL or error), return it
    if state.get("response"):
        return {"response": state["response"]}
    
    try:
        # Fetch session history for context
        history_context = ""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client_http:
                response = await client_http.get(f"{MEMORY_SERVICE}/history/{state['session_id']}")
                if response.status_code == 200:
                    history_data = response.json()
                    if history_data["count"] > 0:
                        recent_entries = history_data["entries"][-3:]  # Last 3 entries
                        history_context = "\n".join([
                            f"- {e['transcription']}: {', '.join(e['actions_taken'])}"
                            for e in recent_entries
                        ])
        except:
            pass
        
        # Build prompt
        tool_summary = "\n".join([
            f"- {r['intent']}: {r['result']}" + (f" (saved to {r['file_path']})" if r.get('file_path') else "")
            for r in state["tool_results"]
        ])
        
        prompt = f"""You are a helpful voice assistant. The user said: "{state['transcription']}"

You performed the following actions:
{tool_summary}

{"Recent conversation history:" + history_context if history_context else ""}

Generate a natural, friendly response summarizing what you did. Be concise and conversational."""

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
                {"role": "system", "content": "You are a helpful voice assistant. Provide natural, friendly responses."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=300
        )
        
        return {
            "response": response.choices[0].message.content.strip()
        }
    
    except Exception as e:
        logger.error(f"Response generation error: {str(e)}")
        # Fallback response
        if state["tool_results"]:
            success_count = sum(1 for r in state["tool_results"] if r["status"] == "success")
            if success_count == len(state["tool_results"]):
                return {"response": "Done! All actions completed successfully."}
            elif success_count > 0:
                return {"response": f"Completed {success_count} out of {len(state['tool_results'])} actions."}
            else:
                return {"response": "I understood your request but ran into an issue executing it. Please try again."}
        else:
            return {"response": "I understood your request but ran into an issue executing it. Please try again."}

async def handle_error(state: ConversationState) -> Dict[str, Any]:
    """
    Handle pipeline errors gracefully
    """
    logger.info(f"Node: handle_error - error={state.get('error')}")
    
    error = state.get("error", "unknown")
    
    if error == "unintelligible_audio":
        response = "I couldn't make out what you said. Please try recording again in a quieter environment."
    else:
        response = "I ran into an issue processing your request. Please try again."
    
    return {
        "response": response
    }
