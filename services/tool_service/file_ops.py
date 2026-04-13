import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

OUTPUT_DIR = "/app/output"

def validate_path(filename: str) -> str:
    """
    Validate and sanitize file path to prevent path traversal
    
    Args:
        filename: Requested filename
    
    Returns:
        Safe absolute path within output directory
    
    Raises:
        ValueError: If path traversal is detected
    """
    if not filename:
        raise ValueError("Filename is required")
    
    # Remove any directory components
    safe_filename = os.path.basename(filename)
    
    # Construct full path
    full_path = os.path.join(OUTPUT_DIR, safe_filename)
    
    # Resolve to absolute path
    resolved_path = os.path.abspath(full_path)
    
    # Ensure it's still within OUTPUT_DIR
    if not resolved_path.startswith(os.path.abspath(OUTPUT_DIR)):
        raise ValueError("Invalid file path — writes are restricted to the output/ directory")
    
    return resolved_path

async def create_file(filename: str, content: str = None) -> dict:
    """
    Create a file in the output directory
    
    Args:
        filename: Target filename
        content: Optional file content
    
    Returns:
        dict with intent, result, file_path, and status
    """
    logger.info(f"Creating file: {filename}")
    
    try:
        # Validate path
        file_path = validate_path(filename)
        
        # Create file
        with open(file_path, "w") as f:
            if content:
                f.write(content)
            else:
                # Write template content
                f.write(f"# {filename}\n\nCreated by VoiceAgent\n")
        
        relative_path = f"output/{os.path.basename(file_path)}"
        
        logger.info(f"File created successfully: {relative_path}")
        
        return {
            "intent": "create_file",
            "result": f"File '{os.path.basename(file_path)}' created successfully",
            "file_path": relative_path,
            "status": "success"
        }
    
    except ValueError as e:
        logger.error(f"Path validation error: {str(e)}")
        raise
    
    except Exception as e:
        logger.error(f"File creation error: {str(e)}")
        raise
