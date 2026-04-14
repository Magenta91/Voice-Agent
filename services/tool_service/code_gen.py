import os
import logging
from groq import Groq
from file_ops import validate_path

logger = logging.getLogger(__name__)

async def generate_code(filename: str, description: str, language: str = None) -> dict:
    """
    Generate code using Groq LLaMA and save to file
    
    Args:
        filename: Target filename
        description: Code description/requirements
        language: Programming language (optional, inferred from filename if not provided)
    
    Returns:
        dict with intent, result, file_path, and status
    """
    logger.info(f"Generating code: {description[:100]}...")
    
    try:
        # Infer language from filename if not provided
        if not language and filename:
            ext = os.path.splitext(filename)[1].lower()
            lang_map = {
                ".py": "Python",
                ".js": "JavaScript",
                ".ts": "TypeScript",
                ".java": "Java",
                ".cpp": "C++",
                ".c": "C",
                ".go": "Go",
                ".rs": "Rust",
                ".rb": "Ruby",
                ".php": "PHP"
            }
            language = lang_map.get(ext, "Python")
        
        # Generate code
        prompt = f"""Generate {language or 'Python'} code for the following requirement:

{description}

Return ONLY the code, no explanations, no markdown formatting."""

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
                {"role": "system", "content": "You are an expert programmer. Generate clean, well-commented code."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1500
        )
        
        code = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present
        if code.startswith("```"):
            lines = code.split("\n")
            code = "\n".join(lines[1:-1]) if len(lines) > 2 else code
        
        # Validate path and write file
        file_path = validate_path(filename)
        
        with open(file_path, "w") as f:
            f.write(code)
        
        relative_path = f"output/{os.path.basename(file_path)}"
        
        logger.info(f"Code generated and saved: {relative_path}")
        
        return {
            "intent": "write_code",
            "result": f"Code generated and saved to '{os.path.basename(file_path)}'",
            "file_path": relative_path,
            "status": "success"
        }
    
    except ValueError as e:
        logger.error(f"Path validation error: {str(e)}")
        raise
    
    except Exception as e:
        logger.error(f"Code generation error: {str(e)}")
        raise
