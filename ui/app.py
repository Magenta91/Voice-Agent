import streamlit as st
import httpx
import uuid
from io import BytesIO
import time
from audiorecorder import audiorecorder

# Page config
st.set_page_config(
    page_title="VoiceAgent",
    page_icon="🎤",
    layout="wide"
)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "history" not in st.session_state:
    st.session_state.history = []
    # Fetch existing history from memory service
    try:
        response = httpx.get(f"{GATEWAY_URL}/memory/{st.session_state.session_id}", timeout=5.0)
        if response.status_code == 200:
            data = response.json()
            st.session_state.history = data.get("entries", [])
    except:
        pass  # If fetch fails, start with empty history

if "awaiting_confirmation" not in st.session_state:
    st.session_state.awaiting_confirmation = False

if "pending_request" not in st.session_state:
    st.session_state.pending_request = None

if "history_loaded" not in st.session_state:
    st.session_state.history_loaded = False

# Constants
GATEWAY_URL = "http://gateway:8000"

def fetch_history():
    """Fetch history from memory service"""
    try:
        response = httpx.get(f"{GATEWAY_URL}/memory/{st.session_state.session_id}", timeout=5.0)
        if response.status_code == 200:
            data = response.json()
            st.session_state.history = data.get("entries", [])
            return True
    except:
        pass
    return False

# Title
st.title("🎤 VoiceAgent")
st.markdown("Voice-controlled AI agent for file creation, code generation, and more")

# Sidebar - Session History
with st.sidebar:
    st.header("Session History")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Refresh", type="secondary"):
            if fetch_history():
                st.success("History refreshed!")
                st.rerun()
            else:
                st.warning("No history found")
    
    with col2:
        if st.button("🗑️ Clear", type="secondary"):
            try:
                response = httpx.delete(f"{GATEWAY_URL}/memory/{st.session_state.session_id}", timeout=10.0)
                if response.status_code == 200:
                    st.session_state.history = []
                    st.session_state.awaiting_confirmation = False
                    st.session_state.pending_request = None
                    st.success("Session cleared!")
                    st.rerun()
            except Exception as e:
                st.error(f"Failed to clear: {str(e)}")
    
    st.markdown("---")
    
    # Display history
    if st.session_state.history:
        st.write(f"**Total entries:** {len(st.session_state.history)}")
        for idx, entry in enumerate(reversed(st.session_state.history)):
            with st.expander(f"#{len(st.session_state.history) - idx}: {entry.get('transcription', 'N/A')[:40]}..."):
                st.write(f"**Time:** {entry.get('timestamp', 'N/A')}")
                st.write(f"**Intents:** {', '.join(entry.get('intents', []))}")
                st.write(f"**Actions:** {', '.join(entry.get('actions_taken', []))}")
                st.write(f"**Status:** {entry.get('status', 'unknown')}")
                if entry.get('results'):
                    st.write(f"**Results:**")
                    for result in entry.get('results', [])[:3]:
                        st.write(f"  - {result[:100]}")
    else:
        st.info("No history yet. Start by recording or uploading audio!")

# Main content
st.header("Audio Input")

# Audio input mode selector
input_mode = st.radio(
    "Select input mode:",
    ["Upload Audio File", "Record from Microphone"],
    horizontal=True
)

audio_data = None

if input_mode == "Upload Audio File":
    uploaded_file = st.file_uploader(
        "Upload an audio file (.wav or .mp3)",
        type=["wav", "mp3"],
        key="audio_upload"
    )
    if uploaded_file:
        audio_data = uploaded_file.read()
        st.audio(audio_data, format=f"audio/{uploaded_file.name.split('.')[-1]}")

else:
    st.info("🎙️ Microphone recording mode")
    st.markdown("Click the button below to start/stop recording:")
    
    # Audio recorder
    audio = audiorecorder("🎤 Click to record", "⏹️ Click to stop")
    
    if len(audio) > 0:
        # Display audio player
        st.audio(audio.export().read())
        
        # Convert to bytes for upload
        audio_data = audio.export().read()
        st.success(f"✅ Recording captured ({len(audio_data)} bytes)")

# Submit button
submit_button = st.button("Submit", type="primary", disabled=not audio_data)

# Handle confirmation flow
if st.session_state.awaiting_confirmation and st.session_state.pending_request:
    st.warning("⚠️ Confirmation Required")
    st.markdown(st.session_state.pending_request.get("response", ""))
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("✅ Confirm", type="primary"):
            # Re-submit with confirmation
            with st.spinner("Executing..."):
                try:
                    files = {"audio_file": ("audio.wav", st.session_state.pending_request["audio_bytes"], "audio/wav")}
                    data = {
                        "session_id": st.session_state.session_id,
                        "confirmed": "true"
                    }
                    
                    response = httpx.post(
                        f"{GATEWAY_URL}/chat",
                        files=files,
                        data=data,
                        timeout=60.0
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Clear confirmation state
                        st.session_state.awaiting_confirmation = False
                        st.session_state.pending_request = None
                        
                        # Display results
                        st.success("✅ Action completed!")
                        
                        # Fetch updated history from server
                        fetch_history()
                        
                        st.rerun()
                    else:
                        st.error(f"Error: {response.status_code}")
                
                except Exception as e:
                    st.error(f"Request failed: {str(e)}")
    
    with col2:
        if st.button("❌ Cancel", type="secondary"):
            st.session_state.awaiting_confirmation = False
            st.session_state.pending_request = None
            st.info("Action cancelled")
            st.rerun()

# Handle initial submission
elif submit_button and audio_data:
    with st.spinner("Processing your request..."):
        try:
            # Send to gateway
            files = {"audio_file": ("audio.wav", audio_data, "audio/wav")}
            data = {"session_id": st.session_state.session_id}
            
            response = httpx.post(
                f"{GATEWAY_URL}/chat",
                files=files,
                data=data,
                timeout=60.0
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Check if confirmation needed
                if result.get("awaiting_confirmation", False):
                    st.session_state.awaiting_confirmation = True
                    st.session_state.pending_request = {
                        "audio_bytes": audio_data,
                        "response": result["response"]
                    }
                    st.rerun()
                
                else:
                    # Display results
                    st.success("✅ Request processed!")
                    
                    # Transcription
                    st.subheader("Transcription")
                    st.info(result["transcription"])
                    
                    # Detected Intents
                    st.subheader("Detected Intents")
                    intent_cols = st.columns(len(result["intents"]) if result["intents"] else 1)
                    for idx, intent in enumerate(result["intents"]):
                        with intent_cols[idx]:
                            st.markdown(f"**{intent}**")
                    
                    # Actions Taken
                    if result["tool_results"]:
                        st.subheader("Actions Taken")
                        for tool_result in result["tool_results"]:
                            status_icon = "✅" if tool_result["status"] == "success" else "❌"
                            st.write(f"{status_icon} **{tool_result['intent']}**: {tool_result['result']}")
                            if tool_result.get("file_path"):
                                st.code(tool_result["file_path"])
                    
                    # Output
                    st.subheader("Output")
                    st.markdown(result["response"])
                    
                    # Fetch updated history from server
                    fetch_history()
            
            else:
                error_data = response.json()
                st.error(f"❌ Pipeline Error (Status {response.status_code})")
                st.write(error_data.get("detail", {}).get("response", "Unknown error"))
        
        except httpx.TimeoutException:
            st.error("❌ Request timed out. Please try again.")
        
        except Exception as e:
            st.error(f"❌ Request failed: {str(e)}")

# Footer
st.markdown("---")
st.caption(f"Session ID: {st.session_state.session_id}")
