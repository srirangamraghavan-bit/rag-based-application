"""Session-scoped conversational memory manager."""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from app.models.schemas import ChatMessage


class ConversationStore:
    """Stores chat sessions and messages in memory with bounded history windows."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._sessions: Dict[str, List[ChatMessage]] = {}
        self._meta: Dict[str, dict] = {}

    def get_or_create_session(self, session_id: Optional[str] = None) -> str:
        with self._lock:
            sid = (session_id or "").strip() or str(uuid.uuid4())
            if sid not in self._sessions:
                self._sessions[sid] = []
                self._meta[sid] = {
                    "session_id": sid,
                    "title": "New Conversation",
                    "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
            return sid

    def add_message(self, session_id: str, message: ChatMessage) -> None:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = []
                self._meta[session_id] = {
                    "session_id": session_id,
                    "title": "New Conversation",
                    "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                }
            self._sessions[session_id].append(message)
            self._meta[session_id]["updated_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            if (
                message.role == "user"
                and self._meta[session_id]["title"] == "New Conversation"
            ):
                snippet = message.content.strip().replace("\n", " ")
                self._meta[session_id]["title"] = (snippet[:48] + "...") if len(snippet) > 48 else snippet

    def get_history(self, session_id: str) -> List[ChatMessage]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def get_recent_window(self, session_id: str, max_turns: Optional[int] = None) -> List[ChatMessage]:
        turns = max_turns or self.max_turns
        with self._lock:
            msgs = self._sessions.get(session_id, [])
            return list(msgs[-(turns * 2) :])

    def list_sessions(self) -> List[dict]:
        with self._lock:
            items = []
            for sid, meta in self._meta.items():
                msgs = self._sessions.get(sid, [])
                items.append(
                    {
                        **meta,
                        "message_count": len(msgs),
                    }
                )
            items.sort(key=lambda x: x["updated_at"], reverse=True)
            return items

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id] = []
                self._meta[session_id]["title"] = "New Conversation"
                self._meta[session_id]["updated_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                return True
            return False

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            removed = self._sessions.pop(session_id, None)
            self._meta.pop(session_id, None)
            return removed is not None
