import logging
from fastapi import APIRouter, Request, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
import httpx
from typing import Optional

logger = logging.getLogger(__name__)

router = APIRouter()

# Service URLs
SERVICES = {
    "stt": "http://stt-service:8001",
    "intent": "http://intent-service:8002",
    "tool": "http://tool-service:8003",
    "memory": "http://memory-service:8004",
    "orchestrator": "http://orchestrator:8005"
}

async def proxy_request(service_name: str, path: str, method: str = "GET", **kwargs):
    """Proxy requests to backend services with timeout and error handling"""
    service_url = SERVICES.get(service_name)
    if not service_url:
        raise HTTPException(status_code=404, detail=f"Service {service_name} not found")
    
    url = f"{service_url}{path}"
    logger.info(f"Proxying {method} request to {service_name}: {url}")
    
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if method == "GET":
                response = await client.get(url, **kwargs)
            elif method == "POST":
                response = await client.post(url, **kwargs)
            elif method == "DELETE":
                response = await client.delete(url, **kwargs)
            else:
                raise HTTPException(status_code=405, detail="Method not allowed")
            
            logger.info(f"Response from {service_name}: status={response.status_code}")
            
            # Return the response with the same status code
            return JSONResponse(
                content=response.json() if response.content else {},
                status_code=response.status_code
            )
    
    except httpx.TimeoutException:
        logger.error(f"Timeout connecting to {service_name}")
        return JSONResponse(
            content={"error": "Service unavailable", "service": service_name},
            status_code=503
        )
    except httpx.ConnectError:
        logger.error(f"Connection error to {service_name}")
        return JSONResponse(
            content={"error": "Service unavailable", "service": service_name},
            status_code=503
        )
    except Exception as e:
        logger.error(f"Error proxying to {service_name}: {str(e)}")
        return JSONResponse(
            content={"error": "Service unavailable", "service": service_name},
            status_code=503
        )

@router.post("/transcribe")
async def transcribe(audio_file: UploadFile = File(...)):
    """Proxy transcription requests to STT service"""
    logger.info(f"Transcribe request: filename={audio_file.filename}, size={audio_file.size}")
    
    files = {"audio_file": (audio_file.filename, await audio_file.read(), audio_file.content_type)}
    return await proxy_request("stt", "/transcribe", method="POST", files=files)

@router.post("/classify")
async def classify(request: Request):
    """Proxy classification requests to Intent service"""
    body = await request.json()
    logger.info(f"Classify request: text_length={len(body.get('text', ''))}")
    return await proxy_request("intent", "/classify", method="POST", json=body)

@router.post("/execute")
async def execute(request: Request):
    """Proxy execution requests to Tool service"""
    body = await request.json()
    logger.info(f"Execute request: intent={body.get('intent')}")
    return await proxy_request("tool", "/execute", method="POST", json=body)

@router.get("/memory/{session_id}")
async def get_memory(session_id: str):
    """Proxy memory retrieval to Memory service"""
    logger.info(f"Memory retrieval request: session_id={session_id}")
    return await proxy_request("memory", f"/history/{session_id}", method="GET")

@router.post("/chat")
async def chat(
    audio_file: UploadFile = File(...),
    session_id: str = Form(...),
    confirmed: Optional[str] = Form(None)
):
    """Proxy chat requests to Orchestrator"""
    logger.info(f"Chat request: session_id={session_id}, confirmed={confirmed}")
    
    files = {"audio_file": (audio_file.filename, await audio_file.read(), audio_file.content_type)}
    data = {"session_id": session_id}
    if confirmed:
        data["confirmed"] = confirmed
    
    return await proxy_request("orchestrator", "/chat", method="POST", files=files, data=data)
