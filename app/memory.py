from langchain_core.chat_history import InMemoryChatMessageHistory
import logging


logger = logging.getLogger(__name__)
# Simple in-memory store
_store = {}


def get_session_history(session_id: str):

    try :
        if session_id not in _store:
            _store[session_id] = InMemoryChatMessageHistory()
        return _store[session_id]

    except Exception:
        logger.exception("Get session history failed for session_id=%s", session_id)
        return InMemoryChatMessageHistory()