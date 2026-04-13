import logging
from typing import Dict, List
from collections import defaultdict

logger = logging.getLogger(__name__)

class MemoryStore:
    """
    In-memory session history store
    Persists for the lifetime of the container
    """
    
    def __init__(self, max_entries_per_session: int = 50):
        self.store: Dict[str, List[dict]] = defaultdict(list)
        self.max_entries = max_entries_per_session
    
    def append(self, session_id: str, entry: dict) -> None:
        """
        Append an entry to session history
        
        Args:
            session_id: Session identifier
            entry: Action entry dict
        """
        self.store[session_id].append(entry)
        
        # Trim to max entries (keep most recent)
        if len(self.store[session_id]) > self.max_entries:
            self.store[session_id] = self.store[session_id][-self.max_entries:]
            logger.info(f"Trimmed session history to {self.max_entries} entries: {session_id}")
    
    def get(self, session_id: str) -> List[dict]:
        """
        Retrieve full session history
        
        Args:
            session_id: Session identifier
        
        Returns:
            List of action entries (empty list if session not found)
        """
        return self.store.get(session_id, [])
    
    def count(self, session_id: str) -> int:
        """
        Get entry count for session
        
        Args:
            session_id: Session identifier
        
        Returns:
            Number of entries
        """
        return len(self.store.get(session_id, []))
    
    def clear(self, session_id: str) -> None:
        """
        Clear session history
        
        Args:
            session_id: Session identifier
        """
        if session_id in self.store:
            del self.store[session_id]
