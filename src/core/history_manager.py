"""
History Manager for persistent conversation storage.

Saves/loads conversation history to/from local JSON files.
Each session_id corresponds to a JSON file in the history/ directory.
"""
import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# History storage directory
HISTORY_DIR = Path(__file__).resolve().parent.parent.parent / "history"


def ensure_history_dir():
    """Create history directory if it doesn't exist."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)


def _session_file_path(session_id: str) -> Path:
    """Get the file path for a given session_id."""
    # Sanitize session_id to prevent path traversal
    safe_id = session_id.replace("/", "_").replace("\\", "_").replace("..", "_")
    return HISTORY_DIR / f"{safe_id}.json"


def save_history(session_id: str, history: list[dict]):
    """Save conversation history for a session to disk."""
    ensure_history_dir()
    file_path = _session_file_path(session_id)
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        logger.debug(f"History saved for session {session_id} ({len(history)} messages)")
    except Exception as e:
        logger.error(f"Failed to save history for session {session_id}: {e}")


def load_history(session_id: str) -> list[dict]:
    """Load conversation history for a session from disk."""
    file_path = _session_file_path(session_id)
    if not file_path.exists():
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        logger.debug(f"History loaded for session {session_id} ({len(history)} messages)")
        return history
    except Exception as e:
        logger.error(f"Failed to load history for session {session_id}: {e}")
        return []


def delete_history(session_id: str) -> bool:
    """Delete the history file for a session."""
    file_path = _session_file_path(session_id)
    if file_path.exists():
        try:
            file_path.unlink()
            logger.info(f"History deleted for session {session_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete history for session {session_id}: {e}")
            return False
    return True  # Already doesn't exist, consider it success


def list_sessions() -> list[dict]:
    """List all sessions with their info (id, message_count, last_update)."""
    ensure_history_dir()
    sessions = []
    for file_path in sorted(HISTORY_DIR.glob("*.json"), key=os.path.getmtime, reverse=True):
        session_id = file_path.stem
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            stat = file_path.stat()
            sessions.append({
                "session_id": session_id,
                "message_count": len(history),
                "last_update": stat.st_mtime,
                "last_update_str": _format_timestamp(stat.st_mtime),
                "preview": _get_preview(history),
            })
        except Exception as e:
            logger.warning(f"Failed to read session {session_id}: {e}")
    return sessions


def delete_all_history() -> int:
    """Delete all history files. Returns number of deleted files."""
    ensure_history_dir()
    count = 0
    for file_path in HISTORY_DIR.glob("*.json"):
        try:
            file_path.unlink()
            count += 1
        except Exception as e:
            logger.error(f"Failed to delete {file_path}: {e}")
    logger.info(f"Deleted {count} history files")
    return count


def _format_timestamp(timestamp: float) -> str:
    """Format a Unix timestamp to a readable string."""
    from datetime import datetime
    dt = datetime.fromtimestamp(timestamp)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _get_preview(history: list[dict], max_len: int = 50) -> str:
    """Get a preview of the first user message."""
    for msg in history:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if len(content) > max_len:
                return content[:max_len] + "..."
            return content
    return "(空)"